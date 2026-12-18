"""Segmentación de lesiones.

Dos motores:
- "nnunet": nnU-Net v2 con un modelo entrenado. Por defecto, el modelo ganador de autoPET III
  (equipo LesionTracer, DKFZ; FDG y PSMA), que necesita el paquete nnunetv2 de
  https://github.com/MIC-DKFZ/autopet-3-submission (ver tools/setup_model.sh). La variable
  NNUNET_MODEL_DIR apunta a la carpeta del modelo (la que contiene dataset.json y fold_X/).
- "threshold": umbral fijo de SUV. Método clásico, solo para probar la app sin GPU ni modelo;
  no excluye captación fisiológica (cerebro, vejiga, riñones) y NO es apto para uso clínico.
"""
from __future__ import annotations

import functools
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

ENGINE = os.environ.get("SEG_ENGINE", "threshold")
MODEL_DIR = os.environ.get("NNUNET_MODEL_DIR", "")
# "auto" = usa todos los folds que haya en la carpeta del modelo (el de autoPET III trae 5).
_folds = os.environ.get("NNUNET_FOLDS", "auto")
FOLDS = None if _folds == "auto" else tuple(int(f) for f in _folds.split(","))
# Etiqueta de "lesión" en la salida del modelo (otros valores, si los hay, se ignoran).
LESION_LABEL = int(os.environ.get("NNUNET_LESION_LABEL", "1"))
CHECKPOINT = os.environ.get("NNUNET_CHECKPOINT", "checkpoint_final.pth")
# Orden de canales del modelo de autoPET: 0000 = CT, 0001 = PET en SUV.
CHANNEL_ORDER = os.environ.get("NNUNET_CHANNELS", "ct,pet").split(",")
if MODEL_DIR and "NNUNET_CHANNELS" not in os.environ:
    # Si el modelo trae dataset.json, se toma de ahí el orden de canales.
    _ds = Path(MODEL_DIR, "dataset.json")
    if _ds.exists():
        _names = json.loads(_ds.read_text()).get("channel_names", {})
        _order = ["pet" if "PET" in v.upper() or "PT" == v.upper() else "ct" if "CT" in v.upper() else ""
                  for _, v in sorted(_names.items(), key=lambda kv: int(kv[0]))]
        # Solo si los nombres son inequívocos: el modelo de autoPET III llama "CT" a ambos
        # canales (normalización tipo CT también para el PET), y ahí vale el orden por defecto.
        if _order and all(_order) and len(set(_order)) == len(_order):
            CHANNEL_ORDER = _order
SUV_THRESHOLD = float(os.environ.get("SUV_THRESHOLD", "4.0"))


def segment(pet_suv: sitk.Image, ct: sitk.Image | None) -> sitk.Image:
    if ENGINE == "nnunet":
        return _segment_nnunet(pet_suv, ct)
    return _segment_threshold(pet_suv)


def _segment_threshold(pet_suv: sitk.Image) -> sitk.Image:
    mask = sitk.Cast(pet_suv >= SUV_THRESHOLD, sitk.sitkUInt8)
    mask.CopyInformation(pet_suv)
    return mask


@functools.lru_cache(maxsize=1)
def _get_predictor():
    """Carga el modelo una sola vez por proceso (cargar 5 folds tarda)."""
    if not MODEL_DIR:
        raise RuntimeError("Falta NNUNET_MODEL_DIR")
    # PyTorch >= 2.6 carga por defecto con weights_only=True y rechaza los checkpoints de
    # nnU-Net (contienen escalares numpy). Los pesos de autoPET III son de fuente confiable
    # (DKFZ, MD5 verificado en setup_model.sh). Se puede desactivar con TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=0.
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predictor = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True,
                                device=device, verbose=False)
    predictor.initialize_from_trained_model_folder(MODEL_DIR, use_folds=FOLDS,
                                                   checkpoint_name=CHECKPOINT)
    return predictor


def _segment_nnunet(pet_suv: sitk.Image, ct: sitk.Image | None) -> sitk.Image:
    if ct is None and "ct" in CHANNEL_ORDER:
        raise ValueError("El modelo necesita la CT y el estudio no la trae")
    predictor = _get_predictor()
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
    mask = sitk.Cast(mask == LESION_LABEL, sitk.sitkUInt8)
    mask.CopyInformation(pet_suv)
    return mask


def as_array(mask: sitk.Image) -> np.ndarray:
    return sitk.GetArrayFromImage(mask)
