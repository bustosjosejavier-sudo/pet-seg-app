"""Métricas cuantitativas a partir de la máscara de lesiones."""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def lesion_metrics(suv: np.ndarray, mask: np.ndarray, spacing_mm: tuple[float, float, float],
                   min_volume_ml: float = 0.1) -> dict:
    """Calcula MTV, TLG, SUVmax/SUVmean globales y por lesión (componente conexa 3D).

    `suv` y `mask` en orden (z, y, x); `spacing_mm` en el orden de SimpleITK (x, y, z).
    """
    voxel_ml = float(np.prod(spacing_mm)) / 1000.0
    labels, n = ndimage.label(mask > 0, structure=np.ones((3, 3, 3)))
    lesions = []
    for i in range(1, n + 1):
        region = labels == i
        vol = region.sum() * voxel_ml
        if vol < min_volume_ml:
            continue
        vals = suv[region]
        com = ndimage.center_of_mass(region)
        lesions.append({
            "volume_ml": round(vol, 3),
            "suv_max": round(float(vals.max()), 3),
            "suv_mean": round(float(vals.mean()), 3),
            "tlg": round(float(vals.mean()) * vol, 3),
            "center_voxel_zyx": [int(round(c)) for c in com],
        })
    lesions.sort(key=lambda l: l["suv_max"], reverse=True)
    mtv = sum(l["volume_ml"] for l in lesions)
    tlg = sum(l["tlg"] for l in lesions)
    return {
        "n_lesions": len(lesions),
        "mtv_ml": round(mtv, 3),
        "tlg": round(tlg, 3),
        "suv_max": max((l["suv_max"] for l in lesions), default=0.0),
        "lesions": lesions,
    }
