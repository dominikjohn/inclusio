"""
inclusio: the AMBCAT workbench (segmentation, meshing, review, painting, rendering and gaussian splats).
Starts the main window (ambcat_meshes.py).

    ./inclusio             in the repository folder: loads the environment and starts this
    python inclusio.py     with the environment already loaded
"""

import sys
from pathlib import Path

# the step folders (gui/, meshing/, ...) on the module path, also for the processes started from the launcher
sys.path.insert(0, str(Path(__file__).resolve().parent / "common"))
import inclusio_paths
inclusio_paths.setup()

import ambcat_meshes  # noqa: E402


if __name__ == "__main__":
    app, window = ambcat_meshes.main()
    app.exec_()
