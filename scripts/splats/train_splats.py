"""
inclusio step 5: trains the gaussian splats of a scan with Spirula Studio (container, Maxwell GPU node
max-hzgg014), one run per variant, each on its own GPU, in parallel.

    python train_splats.py <splat folder> [key=value ...]

    <splat folder>   processed/<scan>/segmentation/splat (written by render_views.py: one subfolder per
                     variant with images/, transforms.json, points3D.ply)
    variants=inclusion,amber_with_inclusion
    preset=synthetic   Spirula preset (synthetic: rendered, constant exposure; also centered-object, 3dgs)
    quality=high       low | medium | high | ultra
    iterations=        steps (default: what the preset and quality give)
    gpus=0,1           GPU indices, one variant per GPU (more variants than GPUs: they wait); gpus=auto: all GPUs
                       of this machine (nvidia-smi -L; cluster nodes have 1 to 4)
    viewer=0           1 = Spirula's web viewer during training, one port per run (7007, 7008, ...);
                       watch from your workstation with: ssh -L 7007:localhost:7007 max-hzgg014, then http://localhost:7007
    extra=             more Spirula flags, e.g. extra="--cap-max 2000000 --sh-degree 3"
    depth_weight=0.05  weight of the depth maps (variant folder has depths/: render_views geometry=1)
    normal_weight=0.01 weight of the normal maps (normals/)
    profile=v2         another setup (PROFILES below, render_views profile= of the same name): Spirula version and
                       flags, data format; the variants then run one after the other (the amber starts from the
                       inclusion's splat)
    delete_renders=1   after a variant's splat is written: delete its images, masks, depths, normals (the splat is
                       the result; sparse/, transforms.json, previews stay). On by default with a profile

Do not press Ctrl-C here while training: it stops all runs (watch a log with tail -f in another terminal).

Results per variant:
    <splat folder>/runs/<variant>/            Spirula's run folder (log, checkpoints, its own outputs)
    <splat folder>/<scan>_<variant>.ply       the trained splat (copied from the run folder)
    <splat folder>/<scan>_<variant>.spz       the same, compressed (Niantic's SPZ, ~9x smaller; ply_to_spz.py)
    <splat folder>/runs/<variant>.log         the console output of the run

The website shows both variants: <sample id>-0.ply = inclusion only, -1.ply = amber with inclusion.
"""

from pathlib import Path

import os
import sys
import time
import shutil
import subprocess

import ply_to_spz

# ============================================================
# CONFIG
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent

# starts Spirula in its container with the GPU (see containers/spirula.sh)
SPIRULA = SCRIPT_DIR / "containers" / "spirula.sh"

DEFAULTS = dict(
    variants="inclusion,amber_with_inclusion",
    preset="synthetic",
    quality="high",
    iterations="",
    gpus="0,1",
    viewer="0",
    extra="",
    depth_weight="0.05",
    normal_weight="0.01",
    profile="",
    delete_renders="",
)

# folders deleted by delete_renders=1
RENDER_FOLDERS = ("images", "masks", "depths", "normals")

# other setups (profile=). v2: the reference Spirula settings (config.json of a reference inclusion and amber
# run): only the values that differ from Spirula's defaults with the synthetic preset (compared with its
# TrainConfig.h of v2026.11.27). Left out on purpose: the reference paths, viewer settings, four keys the
# current Spirula does not have (use_revised_densification, normal_reg_warmup, reg_warmup_length,
# supervision_warmup), and the reference depth settings depth_unit_scale_factor 1 + input_depth_is_ray_depth:
# EXR depth maps are not read by Spirula (PNG only); ours are 16-bit PNG along the camera axis in 1/1000 units,
# so 0.001 and not ray depth. The colour conversion stays ours (EXR_FLAGS). Needs a newer Spirula than the container's
# 2026.10.16 (pca_reg_*, noise_gate_peak_weight, ... are not in it): "spirula" = that binary, run in the container.
PROFILES = {
    "v2": dict(
        spirula="/asap3/petra3/gpfs/common/p05/micro_phase/ambcat-tools/spirula-2026.11.27/spirula",
        data_format="colmap",
        # the amber variant is seeded with the inclusion's trained splat (plus its own seed points)
        seed_from={"amber_with_inclusion": "inclusion"},
        flags=[
            "--quality", "medium", "--num-iterations", "100000", "--steps-per-save", "1000",
            "--colmap-recon-dir", "sparse/0", "--load-masks", "1", "--apply-loss-for-mask", "1",
            "--load-depths", "1", "--load-normals", "1", "--progressive-resolution", "0",
            "--sh-degree", "4", "--background-mode", "color", "--cap-max", "3000000",
            "--noise-gate-peak-weight", "1", "--max-screen-size", "0.1", "--max-screen-size-clip-hardness", "1.1",
            "--floater-suppression", "strong", "--depth-distortion-reg", "0.01", "--rgb-distortion-reg", "0.01",
            "--distortion-reg-warmup", "6000", "--normal-reg-weight", "0.04", "--median-warmup", "6000",
            "--depth-supervision-weight", "0.15", "--normal-supervision-weight", "0.05",
            "--input-depth-is-ray-depth", "0", "--depth-unit-scale-factor", "0.001",
            "--pca-reg-neighbors", "31", "--pca-reg-start-iter", "4500",
            "--opacity-reg", "0.1", "--scale-reg", "0.05", "--sh-reg", "0.15", "--use-calib-warp", "0",
            "--cache-images", "cpu", "--means-lr", "0.000128", "--means-lr-final", "1.6e-06",
            "--opacities-lr", "0.0125", "--image-color-is-linear", "1",
        ],
        # the amber run's own values (replace those above; every flag takes one value here)
        variant_flags={
            "amber_with_inclusion": ["--num-iterations", "120000", "--normal-supervision-weight", "0.01",
                                     "--opacity-reg", "0.03", "--scale-reg", "0.01"],
        },
    ),
}

RUNS_DIR_NAME = "runs"

# Spirula flags per variant. Spirula turns the alpha channel into a yes/no mask at 50 % (src/data: "gated at
# 128") and trains everything below it as empty space: the see-through amber (about 30 % alpha) vanishes and
# only bubbles and cracks are left (seen on cenak_095). Without the mask Spirula lays the RGBA renders
# over its background colour (black, like the website) and learns the partial transparency.
# Reference Spirula settings: rounder splats instead of needles (erank 0.1, default 0.001: fewer spikes and
# flicker), training images kept in RAM (faster; max-hzgg014 has plenty), and the opacity kept when a splat is
# split (start, end, steps; default 0.5 0.55 25000; with start = end the steps change nothing).
COMMON_FLAGS = ["--erank-reg", "0.1", "--cache-images", "cpu"]

# EXR renders hold linear light: Spirula would then keep the splat colours linear too ("follow the input"), and
# the website's viewer shows them as screen colours (too dark). So: screen colours in the splat, and the linear
# images turned into the reference with an ACES curve (like Blender's ACES 1.3 view of the PNG renders).
EXR_FLAGS = ["--splat-color-is-linear", "0", "--image-color-transfer", "aces"]

VARIANT_FLAGS = {
    "inclusion": ["--long-axis-split-opacity-k", "0.5", "0.5", "25000"],
    "amber_with_inclusion": ["--load-masks", "0", "--long-axis-split-opacity-k", "0.5", "0.5", "55000"],
}

# first port of Spirula's web viewer (viewer=1), one per run: two runs on one port fail ("cannot bind port 7007")
VIEWER_PORT = 7007

# seconds between progress lines while the runs are going
STATUS_SECONDS = 60

# ============================================================
# ARGUMENTS
# ============================================================

def parse_args(argv):

    if not argv or "=" in argv[0]:
        print(__doc__)
        sys.exit(1)

    splat_dir = Path(argv[0]).resolve()
    args = dict(DEFAULTS)

    for a in argv[1:]:
        k, _, v = a.partition("=")
        if k not in args:
            print(f"[ERROR] unknown option {k} (see the top of {Path(__file__).name})")
            sys.exit(1)
        args[k] = v

    args["variants"] = [v for v in args["variants"].split(",") if v]

    if args["profile"] and args["profile"] not in PROFILES:
        print(f"[ERROR] unknown profile {args['profile']} (one of {', '.join(PROFILES)})")
        sys.exit(1)

    if args["delete_renders"] == "":
        args["delete_renders"] = "1" if args["profile"] else "0"
    args["gpus"] = [g for g in args["gpus"].split(",") if g] if args["gpus"] != "auto" else all_gpus()

    return splat_dir, args

def all_gpus():
    """Indices of this machine's NVIDIA GPUs (at least ["0"])."""

    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        out = ""

    n = sum(line.startswith("GPU ") for line in out.splitlines())

    print(f"[SPLAT] gpus=auto: {max(n, 1)} GPU(s)", flush=True)

    return [str(i) for i in range(max(n, 1))]

# ============================================================
# ONE RUN
# ============================================================

def command(splat_dir, variant, gpu, args, port, seed=None):

    profile = PROFILES.get(args["profile"])

    if profile:
        return profile_command(splat_dir, variant, gpu, args, profile, seed)

    cmd = [
        str(SPIRULA), "train", args["preset"],
        "--data", str(splat_dir / variant),
        "--data-format", "nerfstudio",
        "--output-dir-prefix", str(splat_dir / RUNS_DIR_NAME),
        "--output-dir-name", variant,
        "--quality", args["quality"],
        "--device", gpu,
    ] + COMMON_FLAGS + VARIANT_FLAGS.get(variant, [])

    if any(p.suffix == ".exr" for p in (splat_dir / variant / "images").glob("view_*")):
        cmd += EXR_FLAGS

    # depth and normal maps (render_views geometry=1): depth along the camera axis, Spirula uses depth only with a
    # weight above 0 (its loss is scale invariant), normals whenever they are there
    # (each map only if its folder holds images: older amber renders have normals only)
    def has(maps):
        folder = splat_dir / variant / maps
        return folder.is_dir() and any(folder.iterdir())

    if has("depths"):
        cmd += ["--depth-supervision-weight", args["depth_weight"], "--input-depth-is-ray-depth", "0"]
    if has("normals"):
        cmd += ["--normal-supervision-weight", args["normal_weight"]]

    # the viewer is on by default in Spirula and keeps the process alive after training
    if args["viewer"] == "1":
        cmd += ["--viewer-port", str(port), "--keep-viewer-alive", "0"]
    else:
        cmd += ["--disable-viewer", "1"]

    if args["iterations"]:
        cmd += ["--num-iterations", args["iterations"]]

    if args["extra"]:
        cmd += args["extra"].split()

    return cmd


def profile_command(splat_dir, variant, gpu, args, profile, seed):
    """Spirula command of a profile: its flags, then ours (data, output, GPU, colour conversion, seed splat)."""

    # the variant's own values replace the common ones (each flag once: flag -> value)
    flags = dict(zip(profile["flags"][::2], profile["flags"][1::2]))
    flags.update(zip(profile["variant_flags"].get(variant, [])[::2], profile["variant_flags"].get(variant, [])[1::2]))

    cmd = [str(SPIRULA), "train", args["preset"], "--data", str(splat_dir / variant),
           "--data-format", profile["data_format"]] + [x for pair in flags.items() for x in pair]

    cmd += ["--output-dir-prefix", str(splat_dir / RUNS_DIR_NAME), "--output-dir-name", variant, "--device", gpu,
            "--disable-viewer", "1"]

    if any(p.suffix == ".exr" for p in (splat_dir / variant / "images").glob("view_*")):
        cmd += EXR_FLAGS

    if seed is not None:
        cmd += ["--init-ply", str(seed), "--init-ply-add-points", "1"]

    if args["iterations"]:
        cmd += ["--num-iterations", args["iterations"]]

    if args["extra"]:
        cmd += args["extra"].split()

    return cmd


def delete_renders(folder):
    """The rendered images and maps of a variant (regenerable, many GB); returns the GB freed."""

    freed = 0

    for name in RENDER_FOLDERS:
        sub = folder / name
        if sub.is_dir():
            freed += sum(f.stat().st_size for f in sub.iterdir() if f.is_file())
            shutil.rmtree(sub)

    return freed / 1e9


def trained_ply(run_dir):
    """The splat Spirula wrote: splat.ply in the run folder (Spirula's name), else the newest .ply."""

    if (run_dir / "splat.ply").exists():
        return run_dir / "splat.ply"

    plys = [p for p in run_dir.rglob("*.ply") if p.name != "points3D.ply"]

    return max(plys, key=lambda p: p.stat().st_mtime) if plys else None

# ============================================================
# MAIN
# ============================================================

def main():

    splat_dir, args = parse_args(sys.argv[1:])

    # processed/<scan>/segmentation/splat or .../segmentation/splat_tests/<test>
    scan = next(p.parent.name for p in splat_dir.parents if p.name == "segmentation")

    todo = []

    profile = PROFILES.get(args["profile"])

    if profile:
        binary = Path(profile["spirula"])
        if not binary.exists():
            print(f"[SPLAT] profile {args['profile']} needs {binary} (a newer Spirula than the container's): unzip "
                  f"the ubuntu-vulkan release of that version into {binary.parent}")
            sys.exit(1)
        # the container runs this binary instead of its own (containers/spirula.sh)
        os.environ["SPIRULA_BIN"] = str(binary)

    for variant in args["variants"]:
        if not (splat_dir / variant / "transforms.json").exists():
            print(f"[SPLAT] {variant}: no transforms.json in {splat_dir / variant} (render first), skipped")
            continue
        todo.append(variant)

    if not todo:
        sys.exit(1)

    (splat_dir / RUNS_DIR_NAME).mkdir(parents=True, exist_ok=True)

    # one run per GPU at a time, further variants wait for a free GPU
    waiting = list(todo)
    running = {}   # gpu -> (variant, process, log file, start time)
    results = {}

    t_start = time.time()
    last_status = 0.0

    while waiting or running:

        for gpu in args["gpus"]:

            if gpu in running or not waiting:
                continue

            # a variant seeded with another one's splat waits for it (profile seed_from)
            seeds = profile["seed_from"] if profile else {}
            ready = [v for v in waiting if seeds.get(v) not in todo or seeds[v] in results]

            if not ready:
                continue

            variant = ready[0]
            waiting.remove(variant)
            seed = None

            if seeds.get(variant) in todo:
                seed = results[seeds[variant]]
                if seed is None:
                    print(f"[SPLAT] {variant}: not trained, its seed ({seeds[variant]}) failed", flush=True)
                    results[variant] = None
                    continue
            elif seeds.get(variant) and (splat_dir / f"{scan}_{seeds[variant]}.ply").exists():
                seed = splat_dir / f"{scan}_{seeds[variant]}.ply"

            port = VIEWER_PORT + args["gpus"].index(gpu)
            cmd = command(splat_dir, variant, gpu, args, port, seed)
            log_path = splat_dir / RUNS_DIR_NAME / f"{variant}.log"
            log = open(log_path, "w")

            print(f"[SPLAT] {scan} {variant} on GPU {gpu}: {' '.join(cmd[1:])}", flush=True)
            print(f"[SPLAT]    log: {log_path}", flush=True)
            if args["viewer"] == "1":
                print(f"[SPLAT]    viewer: http://localhost:{port} (ssh -L {port}:localhost:{port} max-hzgg014)",
                      flush=True)

            running[gpu] = (variant, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log, time.time())

        for gpu, (variant, proc, log, t0) in list(running.items()):

            code = proc.poll()

            if code is None:
                continue

            log.close()
            del running[gpu]

            minutes = (time.time() - t0) / 60

            if code != 0:
                print(f"[SPLAT] {variant}: FAILED (exit code {code}, {minutes:.0f} min), see the log", flush=True)
                results[variant] = None
                continue

            ply = trained_ply(splat_dir / RUNS_DIR_NAME / variant)

            if ply is None:
                print(f"[SPLAT] {variant}: finished but no .ply found in the run folder", flush=True)
                results[variant] = None
                continue

            target = splat_dir / f"{scan}_{variant}.ply"
            shutil.copy2(ply, target)

            print(f"[SPLAT] {variant}: done in {minutes:.0f} min -> {target.name} "
                  f"({target.stat().st_size / 1e6:.0f} MB, from {ply.relative_to(splat_dir)})", flush=True)

            # compressed copy for the website (a failure here leaves the PLY, which is the result)
            try:
                spz, _, before, after = ply_to_spz.convert(target)
                print(f"[SPLAT] {variant}: {spz.name} ({after / 1e6:.0f} MB, {before / max(after, 1):.1f}x smaller)",
                      flush=True)
            except Exception as e:
                print(f"[SPLAT] {variant}: SPZ not written ({e}); the PLY is there", flush=True)

            results[variant] = target

            if args["delete_renders"] == "1":
                print(f"[SPLAT] {variant}: renders deleted ({delete_renders(splat_dir / variant):.1f} GB)", flush=True)

        if running and time.time() - last_status > STATUS_SECONDS:
            last_status = time.time()
            print(f"[SPLAT] {(time.time() - t_start) / 60:.0f} min: running "
                  + ", ".join(f"{v} (GPU {g})" for g, (v, *_ ) in running.items())
                  + (f"; waiting: {', '.join(waiting)}" if waiting else ""), flush=True)

        time.sleep(2)

    failed = [v for v, r in results.items() if r is None]

    print(f"[SPLAT] finished: {len(results) - len(failed)} of {len(results)} variants"
          + (f", failed: {', '.join(failed)}" if failed else ""))

    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
