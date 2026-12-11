"""
inclusio: the saved PLYs of one scan in a napari 3D window (inclusion opaque, amber see-through).

    python view_meshes.py <scan>                 current PLYs in processed/<scan>/segmentation/mesh/
    python view_meshes.py <scan> version=1       an archived version (mesh/versions/<scan>_<name>_v1.ply)

Big meshes are shown as a simplified copy (DISPLAY_TRIANGLES in make_meshes), because the graphics card runs
out of memory at about 400 M triangles. The files are not changed. The launcher starts this with "View saved PLYs".
"""

from pathlib import Path

import sys
import time

import numpy as np

import make_meshes as mm

# ============================================================
# CONFIG
# ============================================================

# napari colormap and opacity per mesh
LOOK = {
    "incluse": dict(colormap="bop orange", opacity=1.0, blending="translucent"),
    "amber": dict(colormap="yellow", opacity=0.18, blending="translucent"),
}

# ============================================================
# MAIN
# ============================================================

def mesh_files(scan, version):

    mesh_dir = mm.BASE_PATH / "processed" / scan / "segmentation" / "mesh"

    files = {}

    for name in mm.MESH_NAMES:
        path = (mesh_dir / "versions" / f"{scan}_{name}_v{version}.ply" if version
                else mesh_dir / f"{scan}_{name}.ply")
        if path.exists():
            files[name] = path

    return files


def load_for_display(path):
    """Mesh in voxel units (napari order z, y, x), simplified if big, faces wound outwards."""

    t0 = time.time()

    verts, faces, comments = mm.read_ply(path)

    version = next((c.split()[-1] for c in comments if "version" in c), "?")

    # ours and Houdini's are in units of 1000 voxels, older files in voxels
    if np.ptp(verts, axis=0).max() < 100:
        verts = verts / mm.VOXEL_SIZE

    # Houdini convention (also ours): wound inwards; napari shades by the winding
    v = verts[faces[::max(1, len(faces) // 2_000_000)]].astype(np.float64)
    if np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2])).sum() < 0:
        faces = faces[:, [0, 2, 1]]

    n = len(faces)

    verts, faces = mm.simplify_for_display(verts, faces, 1)

    print(
        f"[VIEW] {path.name}: version {version}, {n} triangles"
        + (f" (shown: {len(faces)})" if len(faces) != n else "")
        + f", {path.stat().st_size / 1e6:.0f} MB ({time.time() - t0:.1f} s)"
    )

    return verts[:, ::-1], faces


def main():

    args = sys.argv[1:]

    if not args or "=" in args[0]:
        print(__doc__)
        sys.exit(1)

    scan = args[0].strip("/").split("/")[-1]
    version = None

    for a in args[1:]:
        k, _, v = a.partition("=")
        if k == "version":
            version = int(v)
        elif k == "beamtime":
            mm.BASE_PATH = Path(v)

    files = mesh_files(scan, version)

    if not files:
        print(f"[ERROR] no saved PLYs of {scan}" + (f" in version {version}" if version else ""))
        sys.exit(1)

    import napari

    viewer = napari.Viewer(
        title=f"inclusio – Saved PLYs – {scan}" + (f" – version {version}" if version else ""),
        ndisplay=3,
    )

    try:
        from ambcat_style import ICON
        from qtpy.QtGui import QIcon
        viewer.window._qt_window.setWindowIcon(QIcon(str(ICON)))
    except Exception:
        pass

    # inclusion first, the see-through amber on top
    for name in ("incluse", "amber"):
        if name in files:
            verts, faces = load_for_display(files[name])
            viewer.add_surface((verts, faces), name=name, **LOOK[name])

    viewer.reset_view()

    napari.run()


if __name__ == "__main__":
    import gpu_arrays
    gpu_arrays.draw_on_gpu()
    main()
