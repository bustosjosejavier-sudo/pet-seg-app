"""Procesa un estudio DICOM completo: SUV, segmentación, métricas y ficheros de salida."""
from __future__ import annotations

import json
from pathlib import Path

import SimpleITK as sitk

from . import dicom_io, inference, metrics


def run(dicom_dir: Path, out_dir: Path) -> dict:
    """Escribe pet_suv.nii.gz, ct.nii.gz (si hay), mask.nii.gz y metrics.json en `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    info: dict = {}
    pet, ct = dicom_io.load_study(dicom_dir, info)
    sitk.WriteImage(pet, str(out_dir / "pet_suv.nii.gz"))
    if ct is not None:
        sitk.WriteImage(ct, str(out_dir / "ct.nii.gz"))
    mask = inference.segment(pet, ct)
    sitk.WriteImage(mask, str(out_dir / "mask.nii.gz"))
    result = metrics.lesion_metrics(dicom_io.to_numpy(pet), inference.as_array(mask),
                                    pet.GetSpacing())
    result["engine"] = inference.ENGINE
    result["has_ct"] = ct is not None
    result.update(info)
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    return result
