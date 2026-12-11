<p align="center">
  <img src="docs/logos/ambcat_logo.png" alt="AMBCAT" height="110">
</p>

# inclusio

**inclusio** is a pipeline for turning synchrotron micro-CT scans of amber inclusions into 3D models and photorealistic
Gaussian-splat digital twins. This way, the raw volume data of each scan (with a on the order of 50-100 GB) is turned into a rendering that is accessible as a 3D model on browsers (with a new size on the order of 100 MB). 

The pipeline is GUI-based and written in Python. It was developed for AMBCAT, the amber catalogue of scans recorded at
the P05 imaging beamline (PETRA III, DESY), operated by Helmholtz-Zentrum Hereon. An overview of all scans processed with the pipeline can be found [on the project website](https://ambcat.science3d.org). The total volume of raw data used to generate the digital twins surpasses 1 PB.

The pipeline uses Qt launcher (`./inclusio`) to create a GUI from which a number of tasks is handled by the user sequentially:

1. **Segmentation** (`scripts/segmentation/`): GPU (CuPy) segmentation of the reconstructed volume
   in overlapping blocks: bottom-hat and top-hat filtering on a difference of Gaussians, triangle threshold,
   morphological clean-up and hole filling; a separate mask for the amber piece.
2. **Meshing and review** (`scripts/meshing/`): iso-surfaces of the
   inclusion and the amber (VTK flying edges), largest connected components (cc3d), smoothing and
   decimation (pyfqmr), interactive clean-up and painting, written as PLY.
3. **Look and rendering** (`scripts/rendering/`):
   Blender Cycles renders of the meshes from many viewpoints, with a subsurface-scattering material for the
   inclusion and a refractive amber material.
4. **Gaussian splats** (`scripts/splats/`): training of Gaussian splats
   on the renders with Spirula Studio (in an Apptainer container, `scripts/splats/containers/`) and conversion to
   the compressed SPZ format for the web viewer.

Further tools: scan overview and status (`scripts/common/`), binned copies of large reconstructions
(`scripts/segmentation/bin_reco.py`), a local splat viewer (`scripts/splats/view_splats.py`, using the Spirula
Studio viewer in `scripts/splats/splat_viewer/`).

## Layout

    inclusio                    launcher: loads the environment, opens the main window
    activate_environment.sh     Maxwell modules, conda environment, module search path
    scripts/inclusio.py         main window entry point
    scripts/gui/                launcher window (ambcat_meshes.py), shared Qt look, icons
    scripts/common/             scan list, status files, windowing, SLURM jobs, script folders (inclusio_paths.py)
    scripts/segmentation/       segmentation, binned copies of large reconstructions
    scripts/meshing/            meshing, mesh GUI with 3D clean-up, review gallery, batch meshing, PLY viewer
    scripts/rendering/          Blender materials and light, look previews and gallery, renders (Blender scripts)
    scripts/splats/             splat training (Spirula Studio container), SPZ conversion, splat viewer

The scripts import each other by module name; `activate_environment.sh` (or `scripts/inclusio.py`) puts all
script folders on the module search path.

## Requirements

- Linux with an NVIDIA GPU (CUDA) for segmentation, meshing, rendering and splat training
- Python 3.11 with numpy, scipy, scikit-image, tifffile, CuPy, napari, magicgui, qtpy (PyQt5), psutil,
  tqdm, imageio, vtk, connected-components-3d (cc3d), pyfqmr
- Blender 5.x (rendering; run headless by the scripts)
- Spirula Studio (splat training), Apptainer to build its container

On the DESY Maxwell cluster inclusio runs as it is: `activate_environment.sh` loads the modules and the
shared environment in `/asap3/petra3/gpfs/common/p05/micro_phase/` (`inclusio-env`, extra packages in
`ambcat-pylibs`); Blender and Spirula Studio are taken from `ambcat-tools` there. Paths to the beamtime data
and the GPU node (`max-hzgg014`) are set at the top of the scripts and in the launcher's Settings. Elsewhere,
set `INCLUSIO_ENV` to a conda environment with the packages above (and `INCLUSIO_PYLIBS` if some are
installed outside it).

## Usage

    ./inclusio                    # loads the environment and opens the launcher (on the GPU node for
                                  # segmentation, meshing, rendering and splats)
    python scripts/inclusio.py    # with the environment already active

Each script also runs on its own after `source activate_environment.sh`, e.g.
`python scripts/meshing/mesh_batch.py` (its docstring lists the required arguments).

## Partners and funding

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logos/hereon_logo_white.png">
    <img src="docs/logos/hereon_logo.png" alt="Helmholtz-Zentrum Hereon" height="44">
  </picture>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="docs/logos/desy_logo.png" alt="DESY" height="44">
  &nbsp;&nbsp;&nbsp;&nbsp;
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logos/oscars_logo_white.svg">
    <img src="docs/logos/oscars_logo.svg" alt="OSCARS" height="44">
  </picture>
</p>

inclusio was developed at Helmholtz-Zentrum Hereon for AMBCAT. The scans were recorded at P05, the imaging
beamline operated by Hereon at the PETRA III storage ring at DESY. AMBCAT is an
[OSCARS project](https://oscars-project.eu/projects/ambcat-digital-amber-catalogue).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/logos/eu_funded_white.svg">
  <img src="docs/logos/eu_funded.svg" alt="Funded by the European Union" height="40">
</picture>

The OSCARS project has received funding from the European Commission's Horizon Europe Research and Innovation
programme under grant agreement No. 101129751.

## Licence

inclusio is released under the MIT licence (`LICENSE`). The bundled Spirula Studio viewer in
`scripts/splats/splat_viewer/` is a third-party component under GPLv3 (`scripts/splats/splat_viewer/LICENSE`).
The logos in `docs/logos/` (AMBCAT, Hereon, DESY, OSCARS, EU emblem) are not covered by the MIT licence.

## Citation

If you use inclusio, please cite the software (`CITATION.cff`, Zenodo DOI) and the AMBCAT data descriptor.
