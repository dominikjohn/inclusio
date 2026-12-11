#!/usr/bin/env zsh
# Environment of inclusio on the DESY Maxwell cluster: modules, the shared conda environment, extra packages and
# the script folders. Works as it is on Maxwell; elsewhere set INCLUSIO_ENV (a conda environment with the packages
# listed in README.md) and, if needed, INCLUSIO_PYLIBS.
source /etc/profile.d/modules.sh
module load maxwell
module load mamba/3.11
module load cuda/13.0
. mamba-init *

INCLUSIO_SHARED=/asap3/petra3/gpfs/common/p05/micro_phase
mamba activate "${INCLUSIO_ENV:-$INCLUSIO_SHARED/inclusio-env}"

# extra packages (vtk, cc3d, pyfqmr) installed outside the environment:
#   python -m pip install --no-deps --no-cache-dir --target $INCLUSIO_SHARED/ambcat-pylibs vtk connected-components-3d pyfqmr
export INCLUSIO_PYLIBS=${INCLUSIO_PYLIBS:-$INCLUSIO_SHARED/ambcat-pylibs}

# the script folders: the scripts import each other by module name (see scripts/common/inclusio_paths.py)
INCLUSIO_SCRIPTS=${0:A:h}/scripts
export PYTHONPATH=$INCLUSIO_SCRIPTS/gui:$INCLUSIO_SCRIPTS/common:$INCLUSIO_SCRIPTS/segmentation:$INCLUSIO_SCRIPTS/meshing:$INCLUSIO_SCRIPTS/rendering:$INCLUSIO_SCRIPTS/splats:$INCLUSIO_PYLIBS${PYTHONPATH:+:$PYTHONPATH}
