"""
Meshes for many scans with one manual step (review + paint where needed). Headless, no GPU.

    python mesh_batch.py                     all segmented scans of BASE_PATH (make_meshes.py)
    python mesh_batch.py queue.txt           scans of a queue file (scan_overview.py format)
    python mesh_batch.py scans=a,b retry=1   only these scans; retry=1 also redoes failed ones
    python mesh_batch.py repropose=1         only recompute the proposed iso of scans waiting for review
                                             from their existing sweeps (after changing the rule)
    python mesh_batch.py scans=a amber_ply=1   only the amber PLY of these scans (box or from the scan, as chosen in
                                             the review); the inclusion PLY stays; both there -> "done"
    python mesh_batch.py scans=a amber_preview=1
                                             only the amber preview (AMBER settings, contact sheet, no PLY)
                                             of these scans; the state stays (the review starts this)

What one run does with each scan depends on its state in segmentation/mesh_status.json
(see mesh_status.py); run it again after every review round:

    no status, painted   iso sweep at SWEEP_BINNING -> contact sheets, proposed iso -> "proposed"
                         (+ amber preview if missing, shown in the review)
    rerun                more trials at the isos asked for in the review           -> "proposed"
                         (the review gallery also starts this itself: scans=<scan>)
    ok                   PLYs at FINAL_BINNING (incluse + amber) + final sheets    -> "done"
    proposed, paint, done, skip, failed: left alone

The round trip:

    1. python mesh_batch.py            (overnight)
    2. python mesh_review.py           gallery: OK / needs paint / other iso / skip
    3. python make_meshes.py --paint   only if scans were marked "needs paint"
    4. python mesh_batch.py            PLYs for the accepted scans, new sweeps for painted ones
    5. back to 2 until nothing is left to review

Run one batch at a time per beamtime. The log goes to <beamtime>/scratch_cc/_ambcat_logs/mesh_batch.log.
"""

from pathlib import Path

import sys
import time
import datetime
import traceback

import make_meshes as mm
import mesh_trial

# a bin-1 check makes the full-resolution cache, the PLYs use it and delete it (CLEAN_CACHE_WHEN_DONE)
mesh_trial.SAVE_FULL_CACHE = True
import mesh_status as ms

# ============================================================
# CONFIG
# ============================================================

# volume meshed for the inclusion and its output name
VOLUME = "bottomhat"
SAVE_AS = "incluse"

KEEP = 1

# sweep of the inclusion for the proposal (bin 4: bin 2 with 14 isos takes too long)
SWEEP_BINNING = 4
SWEEP_ISO = (35, 40, 45, 50, 55, 60, 70)

# with every new sweep also previews of the tophat at these isos (some inclusions mesh better from the tophat);
# shown in their own row of the review, OK on one makes the scan's PLY from the tophat. Existing sweeps are not
# extended with them
TOPHAT_VOLUME = "tophat"
TOPHAT_ISOS = (40, 60)

# binning of the written PLY
# (same as the GUI default: incluse 1, amber 2)
FINAL_BINNING = mm.FINAL_BINNING[SAVE_AS]

# proposal rule:
# 1. parts breaking off: normally the volume above iso that is NOT kept (noise, debris) shrinks
#    with higher iso; when it grows again by more than BREAK_GROWTH (and more than
#    BREAK_MIN_FRACTION of the kept volume), parts of the animal fell off -> only lower isos
# 2. proposed: PREFERRED_ISO, or the highest intact iso if parts break off below it.
# No roughness rule (lowest iso near the smoothest surface): it works on synthetic data, but on real scans
# roughness rises with iso, so it picks the lowest iso (e.g. 30, with junk such as an air crack) where manual
# review chooses ~50-55 (e.g. cenak_095).
BREAK_GROWTH = 1.1
BREAK_MIN_FRACTION = 0.001
PREFERRED_ISO = 55

# amber surface, written together with the incluse PLY (no remove area: it would cut a hole).
# None = no amber PLY. Amber window: air -> 0, amber -> 64, so iso 32 is half way.
# Binning from make_meshes.FINAL_BINNING (amber 4), smoothing from PLY_SMOOTHING (amber 20).
AMBER = dict(volume="amber_mask", binning=mm.FINAL_BINNING["amber"], iso=mm.AMBER_DEFAULT_ISO, keep=1)

# amber previews per scan: the amber iso + these (the fixed amber iso rarely fits; the review
# chooses the scan's amber iso among them, O on an amber preview)
AMBER_PREVIEW_OFFSETS = (-8, 0, 8)
# and these isos always
AMBER_PREVIEW_EXTRA = (16,)

# delete the binned volumes in scratch_cc/<scan>/mesh_cache when a scan is done
CLEAN_CACHE_WHEN_DONE = True

# the log goes into the beamtime (scratch_cc/_ambcat_logs), not the home folder: a full home quota would stop the
# whole batch at its first log line (OSError 122 Disk quota exceeded)
LOG_DIR_NAME = "_ambcat_logs"

# ============================================================
# SHARED SETTINGS OF THE BEAMTIME (launcher: Settings)
# ============================================================

def current_settings():
    """The values the launcher's Settings dialog shows and edits."""

    return dict(
        preview_volume=VOLUME,
        preview_binning=SWEEP_BINNING,
        preview_isos=list(SWEEP_ISO),
        proposed_iso=PREFERRED_ISO,
        preview_sheets=mm.AUTO_SHEETS,
        protect_min_voxels=mm.PROTECT_MIN_VOXELS,
        incluse_binning=mm.FINAL_BINNING["incluse"],
        incluse_smoothing=mm.PLY_SMOOTHING["incluse"],
        incluse_triangles=mm.PLY_TRIANGLES["incluse"],
        amber_iso=AMBER["iso"],
        amber_binning=mm.FINAL_BINNING["amber"],
        amber_smoothing=mm.PLY_SMOOTHING["amber"],
        amber_triangles=mm.PLY_TRIANGLES["amber"],
        amber_cavity_voxels=mm.MIN_CAVITY_VOXELS["amber"],
        amber_opening_voxels=mm.OPENING_VOXELS["amber"],
        # reconstructed slices below processed/<scan>/ ("" = automatic, mesh_status.find_reco)
        reco_folder="",
    )


# built-in values (before any settings file is applied)
CODE_DEFAULTS = current_settings()


def apply_settings():
    """Applies the shared settings file of mm.BASE_PATH to this module and make_meshes."""

    global VOLUME, SWEEP_BINNING, SWEEP_ISO, PREFERRED_ISO, FINAL_BINNING

    values = ms.read_settings(mm.BASE_PATH)

    mm.apply_settings(values)

    v = {**CODE_DEFAULTS, **values}

    VOLUME = v["preview_volume"]
    SWEEP_BINNING = int(v["preview_binning"])
    SWEEP_ISO = tuple(int(i) for i in v["preview_isos"])
    PREFERRED_ISO = int(v["proposed_iso"])
    AMBER.update(iso=int(v["amber_iso"]), binning=int(v["amber_binning"]))
    FINAL_BINNING = mm.FINAL_BINNING[SAVE_AS]

    if values:
        print(f"[SETTINGS] shared settings of {mm.BASE_PATH.name}: " + ", ".join(f"{k}={values[k]}" for k in sorted(values)))

# ============================================================
# ARGUMENTS
# ============================================================

def read_queue(path):
    """(beamtime or None, scan names) from a scan_overview.py queue file."""

    beamtime = None
    scans = []

    for line in Path(path).read_text().splitlines():

        line = line.strip()

        if line.startswith("# beamtime:"):
            beamtime = Path(line.split(":", 1)[1].strip())

        elif line and not line.startswith("#"):
            scans.append(line)

    return beamtime, scans


def parse_args(argv):

    args = dict(queue="", scans="", retry="0", beamtime="", repropose="0", amber_preview="0", amber_ply="0")

    for a in argv:

        if "=" not in a:
            args["queue"] = a
            continue

        k, _, v = a.partition("=")

        if k not in args:
            print(f"[ERROR] unknown option {k} (see the top of {Path(__file__).name})")
            sys.exit(1)

        args[k] = v

    scans = None

    if args["queue"]:
        beamtime, scans = read_queue(args["queue"])
        if beamtime is not None:
            mm.BASE_PATH = beamtime

    if args["beamtime"]:
        mm.BASE_PATH = Path(args["beamtime"])

    if args["scans"]:
        scans = [s for s in args["scans"].split(",") if s]

    if scans is None:
        scans = [name for name, _ in mm.segmented_scans()]

    # scans this beamtime does not have (e.g. a scan list from another beamtime)
    missing = [s for s in scans if not (mm.BASE_PATH / "processed" / s).is_dir()]
    if missing:
        print(f"[BATCH] not scans of {mm.BASE_PATH}, left out: {', '.join(missing)}")
        scans = [s for s in scans if s not in missing]

    # hidden scans and scans on hold (launcher, shared files in processed/) are left out
    hidden = ms.left_out(mm.BASE_PATH)

    if any(s in hidden for s in scans):
        print(f"[BATCH] hidden / on hold, left out: {', '.join(s for s in scans if s in hidden)}")
        scans = [s for s in scans if s not in hidden]

    AMBER_PREVIEW_ONLY[0] = args["amber_preview"] == "1"
    AMBER_PLY_ONLY[0] = args["amber_ply"] == "1"

    return scans, args["retry"] == "1", args["repropose"] == "1"

# ============================================================
# LOG
# ============================================================

def log(text):

    line = f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}  {text}"

    print(f"[BATCH] {text}", flush=True)

    # the log file is a copy of what is printed: a failed write never stops the batch
    path = mm.BASE_PATH / "scratch_cc" / LOG_DIR_NAME / "mesh_batch.log"

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a") as f:
            f.write(line + "\n")
    except OSError as e:
        if not LOG_FAILED:
            print(f"[BATCH] WARNING: cannot write the log file {path} ({e}); going on without it", flush=True)
        LOG_FAILED.append(path)


LOG_FAILED = []

# ============================================================
# STEPS
# ============================================================

def propose_iso(results):
    """Iso proposed for the review (see the CONFIG), None if nothing was meshed."""

    meshed = sorted((r for r in results if r["triangles"] > 0), key=lambda r: r["iso"])

    if not meshed:
        return None

    intact = meshed[:1]

    for prev, r in zip(meshed, meshed[1:]):

        growth = r["discarded_volume_voxels"] - BREAK_GROWTH * prev["discarded_volume_voxels"]

        if growth > BREAK_MIN_FRACTION * prev["kept_volume_voxels"]:
            print(f"[PROPOSE] parts break off between iso {prev['iso']} and {r['iso']}")
            break

        intact.append(r)

    # the sweep iso closest to PREFERRED_ISO, but not above the highest intact one
    candidates = [r["iso"] for r in intact]

    return min(candidates, key=lambda iso: (abs(iso - PREFERRED_ISO), iso))


def trial_entries(results):
    """What the gallery needs from the trial results (sheet path + numbers, no big lists)."""

    return [
        {k: v for k, v in r.items() if k not in ("panels", "panel_pixels", "sheet_columns")}
        for r in results
    ]


def sheet_layout(results):

    r = results[0]

    return dict(panels=r["panels"], panel_pixels=r["panel_pixels"], sheet_columns=r["sheet_columns"])


def sweep(scan, status):
    """Iso sweep -> proposed. After painting the iso chosen before is proposed again."""

    painted = status.get("state") == "painted"

    results = mesh_trial.run_trials(VOLUME, [SWEEP_BINNING], list(SWEEP_ISO), [KEEP])

    if painted and status.get("iso") is not None:
        iso, by = status["iso"], "chosen before painting"
    else:
        iso, by = propose_iso(results), "rule"

    if iso is None:
        raise ValueError(f"no surface at any iso of the sweep {SWEEP_ISO}")

    # tophat previews (an error there leaves the sweep as it is)
    tophat = None
    if VOLUME != TOPHAT_VOLUME and TOPHAT_ISOS:
        try:
            tophat = [{**e, "kind": "tophat"} for e in trial_entries(
                mesh_trial.run_trials(TOPHAT_VOLUME, [SWEEP_BINNING], list(TOPHAT_ISOS), [KEEP]))]
        except Exception as e:
            traceback.print_exc()
            log(f"{scan}: tophat previews failed ({type(e).__name__}: {e})")

    ms.update_status(
        mm.BASE_PATH, scan,
        state="proposed",
        note=f"iso {iso} ({by})",
        volume=VOLUME,
        binning=SWEEP_BINNING,
        keep=KEEP,
        iso=iso,
        proposed_by=by,
        painted=mm.hand_removed(),
        sheets=mm.sheet_mode() in ("manual", "auto"),
        trials=trial_entries(results),
        error=None,
        **({"tophat_previews": tophat} if tophat else {}),
        **sheet_layout(results),
    )

    log(f"{scan}: proposed iso {iso} ({by})")

    if amber_previews_missing(status):
        try:
            amber_preview(scan)
        except Exception as e:
            traceback.print_exc()
            log(f"{scan}: amber preview failed ({type(e).__name__}: {e}), the review can retry it")


def rerun(scan, status):
    """More trials at the isos asked for in the review (rerun_isos; older files: one rerun_iso)
    -> proposed: that iso if it was one, otherwise the iso proposed before stays."""

    isos = [int(i) for i in (status.get("rerun_isos") or [status["rerun_iso"]])]

    # same volume as the scan's own sweep (the defaults may have changed since); binning as asked for in
    # the review, otherwise the sweep's, so the new previews sit next to the old ones
    volume = status.get("volume", VOLUME)
    sweep_binning = int(status.get("binning", SWEEP_BINNING))
    binning = int(status.get("rerun_binning") or sweep_binning)

    results = mesh_trial.run_trials(volume, [binning], isos, [KEEP])

    trials = [
        t for t in status.get("trials", [])
        if not (t["binning"] == binning and t["iso"] in isos)
    ] + trial_entries(results)

    trials.sort(key=lambda t: (t["binning"], t["iso"]))

    # one new iso at the sweep binning becomes the proposal, otherwise the old one stays (comparison)
    iso = isos[0] if (len(isos) == 1 and binning == sweep_binning) or status.get("iso") is None else status["iso"]

    ms.update_status(
        mm.BASE_PATH, scan,
        state="proposed",
        note=f"iso{'s' if len(isos) > 1 else ''} {', '.join(map(str, isos))} at bin {binning} tried "
             "(asked for in the review)",
        iso=iso,
        proposed_by="review",
        # the review marks the scan until it is looked at again
        new_previews=isos,
        painted=mm.hand_removed(),
        sheets=mm.sheet_mode() in ("manual", "auto"),
        trials=trials,
        rerun_iso=None,
        rerun_isos=None,
        rerun_binning=None,
        error=None,
        **sheet_layout(results),
    )

    log(f"{scan}: trials at iso {', '.join(map(str, isos))}, bin {binning} done")


AMBER_PREVIEW_ONLY = [False]
AMBER_PLY_ONLY = [False]


def amber_ply(scan):
    """Only the amber PLY (box or from the scan, mm.amber_choice), e.g. after a hand-made inclusion in the mesh GUI.
    The inclusion PLY is not touched; with both PLYs there the scan is done."""

    if not mm.in_amber():
        log(f"{scan}: not in amber, no amber PLY")
        return

    result = mm.write_default_amber(source="review (amber only)")

    incluse = mm.MESH_DIR / f"{scan}_incluse.ply"

    if incluse.exists():
        ms.update_status(mm.BASE_PATH, scan, state="done",
                         note=f"amber PLY ({mm.amber_choice()['mode']}) written alone, inclusion PLY kept")

    log(f"{scan}: amber PLY written ({mm.amber_choice()['mode']}): {result['ply']}")

# what the busy mark says per step (shown in other windows)
BUSY_WHAT = dict(sweep="iso sweep", rerun="iso trials", final="writing PLYs")


def amber_preview_isos():
    """Isos of the amber previews: the beamtime's amber iso + AMBER_PREVIEW_OFFSETS, and the scan's chosen one."""

    return sorted({max(1, AMBER["iso"] + o) for o in AMBER_PREVIEW_OFFSETS} | set(AMBER_PREVIEW_EXTRA)
                  | {mm.amber_iso()})


def amber_previews(status):
    """The amber previews of a scan (older status files: the one amber_preview)."""

    if status.get("amber_previews") is not None:
        return status["amber_previews"]

    one = status.get("amber_preview")

    return [one] if one and one.get("sheet") else []


def amber_previews_missing(status):
    """Amber isos without a preview at the amber binning (after mm.set_scan of the scan)."""

    # scan not in amber: no amber previews
    if not mm.in_amber():
        return []

    have = {t["iso"] for t in amber_previews(status) if t.get("binning") == AMBER["binning"] and t.get("sheet")}

    return [i for i in amber_preview_isos() if i not in have]


def amber_preview(scan, status=None):
    """Contact sheet of the amber as the PLY would be made (AMBER settings, no write) -> status "amber_preview",
    shown in the review next to the iso previews (decide there whether the amber is usable or a
    box should replace it). The state of the scan stays."""

    if AMBER is None:
        return

    amber_preview_steps(scan)


def amber_preview_steps(scan):

    status = ms.read_status(mm.BASE_PATH, scan)
    isos = amber_previews_missing(status)

    if not isos:
        log(f"{scan}: amber previews there already")
        return

    results = mesh_trial.run_trials(AMBER["volume"], [AMBER["binning"]], isos, [AMBER["keep"]], use_area=False)

    entries = [{**e, "kind": "amber"} for e in trial_entries(results)]

    previews = [t for t in amber_previews(status) if t["iso"] not in isos] + entries
    previews.sort(key=lambda t: (t["binning"], t["iso"]))

    # region-of-interest scans: amber = the reconstructed cylinder -> box preselected (if nothing chosen yet)
    old = status.get("amber_preview") or {}
    entry = dict(old) if old.get("shape") else None

    if entry is None:
        limits, _ = mm.cached_window(AMBER["volume"])
        vol = mesh_trial.binned_volumes(AMBER["volume"], [AMBER["binning"]], limits)[AMBER["binning"]]
        shape = mm.amber_shape(vol > AMBER["iso"])
        del vol
        entry = {**next((t for t in previews if t["iso"] == AMBER["iso"]), entries[0]), "shape": shape}

    if entry["shape"]["cylindrical"] and not mm.amber_choice_file().exists():
        mm.set_amber_choice("box", by=f"automatic: amber is cylindrical (round {entry['shape']['round']}, "
                                      f"straight {entry['shape']['straight']})")
        log(f"{scan}: amber looks like the reconstructed cylinder ({entry['shape']}): box preselected")

    ms.update_status(mm.BASE_PATH, scan, amber_preview=entry, amber_previews=previews, **sheet_layout(results))

    log(f"{scan}: amber previews (isos {', '.join(map(str, isos))}, bin {AMBER['binning']}) made")


def final(scan, status):
    """PLYs with the accepted iso: incluse at FINAL_BINNING (with the paint), amber."""

    iso = int(status["iso"])
    keep = int(status.get("keep", KEEP))

    note = f"mesh_batch, iso accepted in the review ({status.get('proposed_by', '')})"

    out = {}

    kept = hand_made_inclusion(scan, status)

    if kept:
        # saved in the mesh GUI with exactly this iso / volume / binning after the last hand work: kept, only the
        # amber is written (e.g. Save and exit in the mesh GUI wrote the inclusion but not the amber)
        log(f"{scan}: inclusion PLY v{kept['version']} from the mesh GUI (iso {iso}, bin {FINAL_BINNING}) kept, "
            "amber only")
    else:
        out["incluse"] = mesh_trial.run_trials(
            status.get("volume", VOLUME), [FINAL_BINNING], [iso], [keep],
            write=True, save_as=SAVE_AS, note=note, source="mesh_batch",
        )[0]

    choice = mm.amber_choice()

    if choice["mode"] == "none":
        log(f"{scan}: not in amber, inclusion PLY only")

    elif choice["mode"] == "box":
        # region-of-interest scans: a box around the inclusion instead of the scan's amber (review)
        out["amber"] = dict(
            ply=str(mm.write_box_amber(choice["bigger"], source="mesh_batch", note="box chosen in the review")),
            volume="box", bigger=choice["bigger"], binning=None, iso=None, keep=None, sheet=None,
        )

    elif AMBER is not None:
        # the scan's amber settings: saved in the mesh GUI, else the review's iso and these batch settings
        amber = mm.amber_settings()
        out["amber"] = mesh_trial.run_trials(
            AMBER["volume"], [amber["binning"]], [amber["iso"]], [amber["keep"]], smoothings=(amber["smoothing"],),
            write=True, save_as="amber", note="mesh_batch, the scan's amber settings",
            use_area=False, source="mesh_batch",
        )[0]

    if CLEAN_CACHE_WHEN_DONE:
        for f in mm.cache_dir().glob("*.npy"):
            f.unlink()

    ms.update_status(
        mm.BASE_PATH, scan,
        state="done",
        note=", ".join([f"{SAVE_AS} v{kept['version']} kept (mesh GUI)"] if kept else []
                       + [Path(r["ply"]).name for r in out.values()]),
        final=trial_entries(list(out.values())),
        error=None,
    )

    log(f"{scan}: written " + (", ".join(r["ply"] for r in out.values()) or "nothing new"))


def hand_made_inclusion(scan, status):
    """versions.json entry of the scan's inclusion PLY if it was saved in the mesh GUI with the accepted iso, volume
    and FINAL_BINNING, and no hand work (paint, bubbles, cylinder, sheets) changed after it; else None."""

    entry = ms.current_plys(mm.BASE_PATH, scan).get(SAVE_AS)

    if not entry or entry.get("source", "mesh GUI") != "mesh GUI":
        return None

    if (entry.get("iso") != int(status["iso"]) or entry.get("binning") != FINAL_BINNING
            or entry.get("volume", VOLUME) != status.get("volume", VOLUME)):
        return None

    try:
        written = Path(entry["file"]).stat().st_mtime
    except (KeyError, OSError):
        return None

    hand = mm.hand_work_time()

    return entry if hand is None or hand <= written else None

# ============================================================
# MAIN
# ============================================================

STEPS = {
    None: sweep,
    "painted": sweep,
    "rerun": rerun,
    "ok": final,
}


def step_of(status, retry):
    """Step for the scan's state, None = nothing to do. retry: failed scans redo the failed step."""

    state = status.get("state")

    if state == "failed":
        return {f.__name__: f for f in (sweep, rerun, final)}.get(status.get("failed_step")) if retry else None

    return STEPS.get(state)


def main():

    scans, retry, repropose = parse_args(sys.argv[1:])

    apply_settings()

    statuses = ms.all_statuses(mm.BASE_PATH, scans)

    if repropose:

        for scan in scans:

            status = statuses[scan]

            if status.get("state") != "proposed" or status.get("proposed_by") != "rule":
                continue

            trials = [t for t in status["trials"] if t["binning"] == status.get("binning", SWEEP_BINNING)]

            iso = propose_iso(trials)

            if iso != status.get("iso"):
                ms.update_status(mm.BASE_PATH, scan, state="proposed",
                                 note=f"iso {iso} (rule changed, was {status.get('iso')})", iso=iso)
                log(f"{scan}: proposed iso {status.get('iso')} -> {iso} (new rule)")

        log("repropose finished")
        return

    if AMBER_PLY_ONLY[0]:

        for scan in scans:
            status = ms.read_status(mm.BASE_PATH, scan)
            busy = ms.busy_elsewhere(status)
            if busy:
                log(f"{scan}: left out, busy ({ms.busy_text(busy)})")
                continue
            mm.set_scan(scan)
            ms.mark_busy(mm.BASE_PATH, scan, "writing the amber PLY")
            try:
                amber_ply(scan)
            except Exception as e:
                traceback.print_exc()
                log(f"{scan}: amber PLY FAILED: {type(e).__name__}: {e}")
            finally:
                ms.clear_busy(mm.BASE_PATH, scan)

        log("finished")
        return

    if AMBER_PREVIEW_ONLY[0]:

        for scan in scans:
            status = ms.read_status(mm.BASE_PATH, scan)
            busy = ms.busy_elsewhere(status)
            if busy:
                log(f"{scan}: left out, busy ({ms.busy_text(busy)})")
                continue
            mm.set_scan(scan)
            if not amber_previews_missing(status):
                log(f"{scan}: amber previews exist, left out")
                continue
            ms.mark_busy(mm.BASE_PATH, scan, "amber preview")
            try:
                amber_preview(scan)
            except Exception as e:
                traceback.print_exc()
                ms.update_status(mm.BASE_PATH, scan, amber_preview=dict(kind="amber", error=f"{type(e).__name__}: {e}"))
                log(f"{scan}: amber preview FAILED: {type(e).__name__}: {e}")
            finally:
                ms.clear_busy(mm.BASE_PATH, scan)

        log("finished")
        return

    todo = [scan for scan in scans if step_of(statuses[scan], retry) is not None]

    counts = {}

    for scan in scans:
        s = statuses[scan].get("state") or "new"
        counts[s] = counts.get(s, 0) + 1

    log(
        f"{mm.BASE_PATH}: {len(scans)} scans ("
        + ", ".join(f"{n} {k}" for k, n in sorted(counts.items()))
        + f"), {len(todo)} to do"
    )

    t_start = time.time()

    for i, scan in enumerate(todo):

        # the gallery may have changed the state since the start
        status = ms.read_status(mm.BASE_PATH, scan)

        step = step_of(status, retry)

        if step is None:
            continue

        # another server (or window) works on it right now: left alone
        busy = ms.busy_elsewhere(status)

        if busy:
            log(f"[{i + 1}/{len(todo)}] {scan}: left out, busy ({ms.busy_text(busy)})")
            continue

        log(f"[{i + 1}/{len(todo)}] {scan}: {step.__name__}")

        mm.set_scan(scan)

        ms.mark_busy(mm.BASE_PATH, scan, BUSY_WHAT.get(step.__name__, step.__name__))

        t0 = time.time()

        try:
            step(scan, status)

        except Exception as e:

            traceback.print_exc()

            ms.update_status(
                mm.BASE_PATH, scan,
                state="failed",
                note=f"{step.__name__}: {e}",
                error=f"{type(e).__name__}: {e}",
                failed_step=step.__name__,
            )

            log(f"{scan}: FAILED in {step.__name__}: {type(e).__name__}: {e}")

        finally:
            ms.clear_busy(mm.BASE_PATH, scan)

        elapsed = time.time() - t_start
        left = elapsed / (i + 1) * (len(todo) - i - 1)

        log(f"{scan}: {time.time() - t0:.0f} s, about {left / 3600:.1f} h left")

    log("finished")


if __name__ == "__main__":
    main()
