"""
Windowing (float -> 8-bit) and the per-scan settings file, shared by
ambcat_meshes.py and make_meshes.py so both produce
identical 8-bit data and read/write the same export_settings.json.
"""

import json
import datetime

import numpy as np

from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

# ============================================================
# AUTO WINDOW CONFIG
# ============================================================

# 8-bit grey level the amber peak is mapped to (255 = white)
AMBER_TARGET = 64

# low limit of amber = air peak + N x air noise. 0 because a larger N (noise measured at full resolution)
# can put the limit on the amber peak (e.g. cenak_095: low 5.5e-5 with N = 3, amber 6.8e-5, air -1.0e-5): about
# half of the amber voxels are then cut to 0 before binning, and where the amber is darker (slow grey drift
# across the block) it disappears completely and the amber mesh frays. With the limit at the air peak,
# iso AMBER_TARGET / 2 (32) is the midpoint between air and amber and the noise is averaged out by the binning.
AIR_NOISE_SIGMAS = 0.0

# high limit of incluse / tophat / bottomhat = this percentile of the non-zero voxels
HIGH_PERCENTILE = 99.5

# histogram uses every Nth voxel in each direction
HIST_STEP = 4

# ============================================================
# 8-BIT CONVERSION
# ============================================================

def to_uint8(img, low, high):

    scaled = (
        img.astype(np.float32)
        - low
    ) / (
        high - low
    )

    np.clip(
        scaled,
        0,
        1,
        out=scaled
    )

    return (
        scaled * 255
    ).astype(np.uint8)

# ============================================================
# AUTO WINDOW
# ============================================================

def sample_nonzero(volume):

    s = volume[
        ::HIST_STEP,
        ::HIST_STEP,
        ::HIST_STEP
    ].ravel()

    # exact zeros are the masked-out region, not data
    return s[s != 0].astype(np.float32)


def suggest_amber_limits(s):
    """s: sample of the non-zero amber voxels (see sample_nonzero)."""

    lo_r, hi_r = np.percentile(
        s,
        (0.1, 99.9)
    )

    counts, edges = np.histogram(
        s,
        bins=1024,
        range=(lo_r, hi_r)
    )

    centers = 0.5 * (edges[:-1] + edges[1:])

    smooth = gaussian_filter1d(
        counts.astype(np.float64),
        sigma=4
    )

    peaks, props = find_peaks(
        smooth,
        prominence=0.05 * smooth.max()
    )

    # the two most prominent peaks, sorted by grey value: air, amber
    best = peaks[
        np.argsort(props["prominences"])[::-1][:2]
    ]

    best = np.sort(best)

    info = {}

    if len(best) == 2:

        air = float(centers[best[0]])
        amb = float(centers[best[1]])

        # one-sided RMS below the air peak = noise sigma (not disturbed by the amber)
        below = s[s < air]

        noise = float(
            np.sqrt(np.mean((below - air) ** 2))
            if below.size
            else 0.0
        )

        low = air + AIR_NOISE_SIGMAS * noise

        if low >= amb:

            low = 0.5 * (air + amb)

            info["warning"] = (
                "air and amber overlap, low set halfway between the peaks"
            )

        info.update(
            air_level=air,
            air_noise=noise,
        )

    else:

        # no air in the field of view (amber larger than FOV) or no clear peaks
        amb = float(
            centers[best[0]]
            if len(best)
            else np.median(s)
        )

        low = float(lo_r)

        info["warning"] = (
            "no separate air peak found, low = 0.1 percentile"
        )

    high = low + (amb - low) * 255.0 / AMBER_TARGET

    info.update(
        amber_level=amb,
        amber_target=AMBER_TARGET,
        air_noise_sigmas=AIR_NOISE_SIGMAS,
    )

    return (float(low), float(high)), info


def suggest_high_limits(s, percentile=HIGH_PERCENTILE):
    """s: sample of the non-zero voxels (see sample_nonzero)."""

    high = float(
        np.percentile(s, percentile)
        if s.size
        else 1.0
    )

    return (0.0, high), dict(high_percentile=percentile)


# export folder name -> suggestion function
SUGGEST = {
    "amber_mask": suggest_amber_limits,
    "incluse_mask": suggest_high_limits,
    "tophat": suggest_high_limits,
    "bottomhat": suggest_high_limits,
}


def format_info(limits, info):

    return (
        f"{limits[0]:.5g} .. {limits[1]:.5g}  "
        + ", ".join(
            f"{k}={v:.5g}" if isinstance(v, float) else f"{k}={v}"
            for k, v in info.items()
        )
    )

# ============================================================
# SETTINGS FILE
# ============================================================

def load_settings(path):

    if path.exists():
        return json.loads(path.read_text())

    return {}


def update_settings(path, scan_name, base_path, section, key, entry):

    settings = load_settings(path)

    settings.update(
        scan=scan_name,
        beamtime=str(base_path),
    )

    settings.setdefault(section, {})[key] = entry

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    path.write_text(
        json.dumps(settings, indent=2)
    )


def save_export_settings(path, scan_name, base_path, export_name, contrast_limits, auto_info):

    update_settings(
        path,
        scan_name,
        base_path,
        "exports",
        export_name,
        dict(
            contrast_limits=[float(v) for v in contrast_limits],
            exported_at=datetime.datetime.now().isoformat(timespec="seconds"),
            auto_suggestion=auto_info,
        )
    )

    print(
        f"[SETTINGS] {export_name} limits "
        f"{contrast_limits[0]:.5g} .. {contrast_limits[1]:.5g} "
        f"saved to {path}"
    )


def saved_export_limits(path, export_name):

    entry = load_settings(path).get("exports", {}).get(export_name)

    return entry["contrast_limits"] if entry else None
