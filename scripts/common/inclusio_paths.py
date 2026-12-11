"""
Folders of the inclusio scripts. The scripts import each other by module name (import make_meshes, ...), so all step
folders must be on the module search path: activate_environment.sh puts them on PYTHONPATH, inclusio.py calls setup()
(which also passes them on to every process it starts).

    gui/            launcher (ambcat_meshes.py) and the shared Qt look
    common/         scan list, status files, windowing, cluster jobs
    segmentation/   segmentation of the reconstructed volumes, binned copies of large scans
    meshing/        meshes, mesh GUI, review gallery, batch meshing
    rendering/      Blender materials, look previews, renders for the splats (the Blender scripts live here)
    splats/         gaussian splat training (Spirula Studio container), SPZ conversion, splat viewer
"""

import os
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent
REPO = SCRIPTS.parent
FOLDERS = ("gui", "common", "segmentation", "meshing", "rendering", "splats")


def folders():
    return [str(SCRIPTS / name) for name in FOLDERS]


def setup():
    """Puts the step folders on sys.path and on PYTHONPATH (for the processes started from here)."""

    dirs = folders()

    sys.path[:0] = [d for d in dirs if d not in sys.path]

    old = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p and p not in dirs]
    os.environ["PYTHONPATH"] = os.pathsep.join(dirs + old)


def script(name):
    """Path of a script given by its file name, e.g. script("mesh_batch.py")."""

    for folder in FOLDERS:
        path = SCRIPTS / folder / name
        if path.exists():
            return path

    raise FileNotFoundError(f"{name} is in none of the script folders {', '.join(FOLDERS)}")
