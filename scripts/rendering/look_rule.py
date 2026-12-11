"""
Which subsurface value of the inclusion (reference-scene units, blender_shader.SPIDER_SUBSURFACE_VALUE) look_preview.py
proposes for a scan. Pure Python: look_preview.py (in Blender), look_review.py and splat_batch.py use it, and the
review proposes again from the stored numbers whenever it opens, so a better rule needs no new previews.

    propose(look)    look = the scan's segmentation/look/look.json: per value the brightness of the inclusion in
                     each preview ("luma": {value: [per view]}) and the thickness statistics ("thickness")

Rule v1 (calibrated on one scan): the value whose previews are closest to the brightness of the reference
choice on cenak_095 (0.002: neither dark and dull nor pale and waxy). look.json keeps "chosen" next to the numbers,
so the rule can be refitted from the choices made, e.g. as a fit of the chosen value over the thickness statistics.
"""

# ============================================================
# CONFIG
# ============================================================

RULE = "v1: brightness closest to cenak_095 at 0.002"

# mean brightness (0..1, Rec. 709 luma of the stored PNG values, over the inclusion's pixels, median of the views)
# of cenak_095's previews at the reference value 0.002 (measured with look_preview.py)
TARGET_LUMA = 0.31

# ============================================================
# RULE
# ============================================================

def median(values):

    values = sorted(values)
    n = len(values)

    return 0.5 * (values[(n - 1) // 2] + values[n // 2]) if n else None


def propose(look):
    """Proposed value (float) for this look.json, None without previews."""

    luma = {float(v): median(l) for v, l in look.get("luma", {}).items() if l}

    if not luma:
        return None

    return min(luma, key=lambda v: (abs(luma[v] - TARGET_LUMA), v))
