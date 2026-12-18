"""Métricas cuantitativas a partir de la máscara de lesiones."""
from __future__ import annotations

import os

import numpy as np
from scipy import ndimage

# Lesiones menores a este volumen se marcan "revisar": en la prueba con 10 pacientes todos los
# falsos positivos medían < 1 ml, pero también hay lesiones reales pequeñas, así que no se borran.
REVIEW_MAX_ML = float(os.environ.get("REVIEW_MAX_ML", "1.0"))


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
            "revisar": bool(vol < REVIEW_MAX_ML),
        })
    lesions.sort(key=lambda l: l["suv_max"], reverse=True)
    firm = [l for l in lesions if not l["revisar"]]
    return {
        "n_lesions": len(lesions),
        "n_revisar": len(lesions) - len(firm),
        "mtv_ml": round(sum(l["volume_ml"] for l in lesions), 3),
        "tlg": round(sum(l["tlg"] for l in lesions), 3),
        "suv_max": max((l["suv_max"] for l in lesions), default=0.0),
        # Totales sin las lesiones marcadas "revisar"
        "mtv_ml_sin_revisar": round(sum(l["volume_ml"] for l in firm), 3),
        "tlg_sin_revisar": round(sum(l["tlg"] for l in firm), 3),
        "lesions": lesions,
    }
