#!/bin/bash
# Starts Spirula Studio in its container with the GPU (Maxwell, max-hzgg014):
#     scripts/splats/containers/spirula.sh --help
#     scripts/splats/containers/spirula.sh train <dataset folder> ...
#     scripts/splats/containers/spirula.sh --vulkaninfo      check: the NVIDIA GPU must show up as a Vulkan device
# SPIRULA_SIF: the built container (default: ambcat-tools/spirula.sif)
# SPIRULA_BIN: run this Spirula binary (under /asap3) instead of the container's own

SIF=${SPIRULA_SIF:-/asap3/petra3/gpfs/common/p05/micro_phase/ambcat-tools/spirula.sif}

# with the DISPLAY of an ssh -X session the NVIDIA Vulkan driver tries to reach an X server and crashes
# (segmentation fault in vulkaninfo); training needs no display
unset DISPLAY

# apptainer comes as a module on Maxwell
command -v apptainer >/dev/null || { source /etc/profile.d/modules.sh 2>/dev/null; module load apptainer; }

# The host's NVIDIA Vulkan registration points to /usr/lib64/libGLX_nvidia.so.0, which does not exist in the
# container; --nv brings the library in under /.singularity.d/libs (on the library path). So the container
# gets a copy that names the library only, and the Vulkan loader finds it there.
HOST_ICD=/usr/share/vulkan/icd.d/nvidia_icd.x86_64.json
ICD_DIR=$(mktemp -d)
trap 'rm -rf "$ICD_DIR"' EXIT
sed -E 's#"library_path"[[:space:]]*:[[:space:]]*"[^"]*/([^"/]+)"#"library_path": "\1"#' "$HOST_ICD" > "$ICD_DIR/nvidia_icd.json"

RUN=(apptainer exec --nv
     --bind /asap3
     --bind "$ICD_DIR":/opt/vulkan-icd
     --env VK_ICD_FILENAMES=/opt/vulkan-icd/nvidia_icd.json
     "$SIF")

if [ "$1" = "--vulkaninfo" ]; then
    "${RUN[@]}" vulkaninfo --summary
else
    # SPIRULA_BIN: another Spirula binary under /asap3 (bound), run with the container's libraries (train_splats.py
    # profile=v2 needs a newer version than the one built in)
    "${RUN[@]}" "${SPIRULA_BIN:-/opt/spirula/spirula}" "$@"
fi
