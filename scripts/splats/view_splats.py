"""
Shows the trained splats of a scan in the browser, using Spirula Studio's web viewer in splat_viewer/:

    python view_splats.py <scan> [variant=both] [test=] [compare=0] [beamtime=...] [browser=1]

    variant=both               inclusion and amber_with_inclusion, one browser tab each
    variant=inclusion          only this variant (or amber_with_inclusion)
    browser=0                  only print the addresses, to open them in another browser
    test=3072px_2048s          the splats of a comparison render in splat_tests/<test> (see splat_batch.py test=)
    compare=1                  with test=, also show the normal splats in tabs side by side

The viewer and the splats (processed/<scan>/segmentation/splat/<scan>_<variant>.ply) are served on a free
local port while this runs. The launcher stops it when it closes or opens the next scan.
The browser is a private Firefox with its own temporary profile. An already open Firefox may run on another
machine, such as the FastX node, where the local address does not reach this server.
Needs WebGL2. Mouse: drag to turn, right-drag to move, wheel to zoom.
"""

from pathlib import Path

import os
import sys
import shutil
import signal
import tempfile
import subprocess
import functools
import webbrowser
import http.server

import splat_batch as sb

# ============================================================
# CONFIG
# ============================================================

VIEWER_DIR = Path(__file__).resolve().parent / "splat_viewer"

# only this machine can reach the viewer
HOST = "127.0.0.1"

# preferences of the private Firefox: no welcome pages, WebGL also without a GPU (FastX)
FIREFOX_PREFS = {
    "browser.shell.checkDefaultBrowser": False,
    "browser.startup.homepage_override.mstone": "ignore",
    "browser.aboutwelcome.enabled": False,
    "trailhead.firstrun.didSeeAboutWelcome": True,
    "datareporting.policy.dataSubmissionPolicyBypassNotification": True,
    "datareporting.healthreport.uploadEnabled": False,
    "toolkit.telemetry.reportingpolicy.firstRun": False,
    "browser.sessionstore.resume_from_crash": False,
    "webgl.force-enabled": True,
    "webgl.disabled": False,
}

# ============================================================
# SERVER
# ============================================================

class Handler(http.server.SimpleHTTPRequestHandler):

    # module scripts and WebAssembly need their proper types
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".js": "text/javascript",
        ".wasm": "application/wasm",
        ".ply": "application/octet-stream",
    }

    def log_message(self, fmt, *args):
        # one line per splat file, not per request
        if self.path.endswith(".ply") and args and str(args[1]) == "200":
            print(f"[SPLATS] browser loads {self.path.lstrip('/')}", flush=True)


def serve_folder(scan, splats):
    """Temporary folder with links to the viewer files and the splats (the server only sees this)."""

    folder = Path(tempfile.mkdtemp(prefix=f"ambcat_splats_{scan}_"))

    for entry in VIEWER_DIR.iterdir():
        (folder / entry.name).symlink_to(entry)

    for name, path in splats:
        (folder / name).symlink_to(path)

    return folder


def start_firefox(urls):
    """Private Firefox on this machine with the urls as tabs; (process, profile folder) or (None, None)."""

    firefox = shutil.which("firefox")

    if firefox is None:
        return None, None

    profile = Path(tempfile.mkdtemp(prefix="ambcat_firefox_"))

    (profile / "user.js").write_text("".join(
        f'user_pref("{k}", {str(v).lower() if isinstance(v, bool) else repr(v).replace(chr(39), chr(34))});\n'
        for k, v in FIREFOX_PREFS.items()
    ))

    proc = subprocess.Popen([firefox, "--no-remote", "--profile", str(profile)] + urls,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    return proc, profile

# ============================================================
# MAIN
# ============================================================

def main():

    if not sys.argv[1:] or "=" in sys.argv[1]:
        print(__doc__)
        sys.exit(1)

    scan = sys.argv[1]
    args = dict(variant="both", beamtime="", browser="1", test="", compare="0")

    for a in sys.argv[2:]:
        k, _, v = a.partition("=")
        if k not in args:
            print(__doc__)
            sys.exit(1)
        args[k] = v

    import make_meshes as mm
    base_path = Path(args["beamtime"]) if args["beamtime"] else mm.BASE_PATH

    variants = list(sb.VARIANTS) if args["variant"] == "both" else [args["variant"]]

    # (name in the browser, file): a comparison render's files carry its name, the normal ones stay as they are
    sources = [(args["test"], sb.splat_dir(base_path, scan, args["test"]))] if args["test"] else []
    if not args["test"] or args["compare"] == "1":
        sources.insert(0, ("", sb.splat_dir(base_path, scan)))

    splats = [((f"{test}_" if test else "") + f"{scan}_{v}.ply", folder / f"{scan}_{v}.ply")
              for v in variants for test, folder in sources]
    splats = [(name, p) for name, p in splats if p.exists()]

    if not splats:
        print(f"[SPLATS] no splats of {scan} in {', '.join(str(f) for _, f in sources)}. Run 5 Splat first.")
        sys.exit(1)

    folder = serve_folder(scan, splats)

    server = http.server.ThreadingHTTPServer((HOST, 0), functools.partial(Handler, directory=str(folder)))
    port = server.server_address[1]

    print(f"[SPLATS] {scan}: serving {len(splats)} splat(s) on port {port} (stop: Ctrl-C or close the launcher)")

    urls = []

    for name, path in splats:
        urls.append(f"http://{HOST}:{port}/index.html?model={name}")
        print(f"[SPLATS] {name} ({path.stat().st_size / 1e6:.0f} MB): {urls[-1]}", flush=True)

    firefox, profile = (None, None)

    if args["browser"] == "1":

        firefox, profile = start_firefox(urls)

        if firefox is not None:
            print("[SPLATS] opened in a private Firefox on this machine. Closing it stops nothing else.", flush=True)
        elif not all(webbrowser.open_new_tab(u) for u in urls):
            print("[SPLATS] no browser found. Open the addresses above in a browser ON THIS MACHINE.", flush=True)

    # a plain kill (SIGTERM) also closes Firefox and removes the temporary folders
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if firefox is not None:
            firefox.terminate()
        if profile is not None:
            shutil.rmtree(profile, ignore_errors=True)
        for entry in folder.iterdir():
            entry.unlink()
        os.rmdir(folder)


if __name__ == "__main__":
    main()
