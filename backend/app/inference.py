"""Segmentación de lesiones.

Dos motores:
- "nnunet": nnU-Net v2 con un modelo entrenado (p. ej. pesos públicos de autoPET o el modelo
  ajustado con datos propios). Requiere `pip install nnunetv2 torch` y la variable
  NNUNET_MODEL_DIR apuntando a la carpeta del modelo (la que contiene dataset.json y fold_X/).
- "threshold": umbral fijo de SUV. Método clásico, solo para probar la app sin GPU ni modelo;
  no excluye captación fisiológica (cerebro, vejiga, riñones) y NO es apto para uso clínico.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

ENGINE = os.environ.get("SEG_ENGINE", "threshold")
MODEL_DIR = os.environ.get("NNUNET_MODEL_DIR", "")
FOLDS = tuple(int(f) for f in os.environ.get("NNUNET_FOLDS", "0").split(","))
CHECKPOINT = os.environ.get("NNUNET_CHECKPOINT", "checkpoint_final.pth")
# Orden de canales del modelo de autoPET: 0000 = CT, 0001 = PET en SUV.
CHANNEL_ORDER = os.environ.get("NNUNET_CHANNELS", "ct,pet").split(",")
SUV_THRESHOLD = float(os.environ.get("SUV_THRESHOLD", "4.0"))


def segment(pet_suv: sitk.Image, ct: sitk.Image | None) -> sitk.Image:
    if ENGINE == "nnunet":
        return _segment_nnunet(pet_suv, ct)
    return _segment_threshold(pet_suv)


def _segment_threshold(pet_suv: sitk.Image) -> sitk.Image:
    mask = sitk.Cast(pet_suv >= SUV_THRESHOLD, sitk.sitkUInt8)
    mask.CopyInformation(pet_suv)
    return mask


def _segment_nnunet(pet_suv: sitk.Image, ct: sitk.Image | None) -> sitk.Image:
    if ct is None and "ct" in CHANNEL_ORDER:
        raise ValueError("El modelo necesita la CT y el estudio no la trae")
    if not MODEL_DIR:
        raise RuntimeError("Falta NNUNET_MODEL_DIR")
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predictor = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True,
                                device=device, verbose=False)
    predictor.initialize_from_trained_model_folder(MODEL_DIR, use_folds=FOLDS,
                                                   checkpoint_name=CHECKPOINT)
    channels = {"pet": pet_suv, "ct": ct}
    with tempfile.TemporaryDirectory() as tmp:
        inp, out = Path(tmp, "in"), Path(tmp, "out")
        inp.mkdir()
        for i, name in enumerate(CHANNEL_ORDER):
            # nnU-Net espera <caso>_0000.nii.gz, <caso>_0001.nii.gz ...
            sitk.WriteImage(channels[name], str(inp / f"study_{i:04d}.nii.gz"))
        predictor.predict_from_files(str(inp), str(out), save_probabilities=False,
                                     overwrite=True, num_processes_preprocessing=1,
                                     num_processes_segmentation_export=1)
        mask = sitk.ReadImage(str(out / "study.nii.gz"))
    mask = sitk.Cast(mask > 0, sitk.sitkUInt8)
    mask.CopyInformation(pet_suv)
    return mask


def as_array(mask: sitk.Image) -> np.ndarray:
    return sitk.GetArrayFromImage(mask)
