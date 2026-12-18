"""Lectura de series DICOM PET/CT, cálculo de SUV y conversión a NIfTI."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

F18_HALF_LIFE_S = 6586.2  # Flúor-18, por si la cabecera no trae RadionuclideHalfLife


@dataclass
class Series:
    modality: str
    uid: str
    files: list[str]
    first: pydicom.Dataset


def find_series(root: Path) -> dict[str, Series]:
    """Agrupa todos los ficheros DICOM bajo `root` por SeriesInstanceUID."""
    series: dict[str, Series] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True)
        except Exception:
            continue
        uid = str(getattr(ds, "SeriesInstanceUID", ""))
        if not uid or not hasattr(ds, "Modality"):
            continue
        if uid not in series:
            series[uid] = Series(ds.Modality, uid, [], ds)
        series[uid].files.append(str(path))
    return series


def describe(s: Series) -> str:
    return str(getattr(s.first, "SeriesDescription", "") or "")


def _pet_score(s: Series) -> tuple:
    """Prefiere series originales (no MIP/derivadas), con corrección de atenuación, y más cortes."""
    image_type = [str(t).upper() for t in getattr(s.first, "ImageType", [])]
    corrected = [str(t).upper() for t in getattr(s.first, "CorrectedImage", [])]
    desc = describe(s).upper()
    original = "DERIVED" not in image_type and "MIP" not in desc
    attn = "ATTN" in corrected or ("NAC" not in desc and not corrected)
    return (original, attn, len(s.files))


def pick_pet_ct(series: dict[str, Series], pet_hint: str | None = None
                ) -> tuple[Series, Series | None]:
    """Elige la serie PET y la CT.

    PET: si `pet_hint` (o la variable PET_SERIES) está definido, la primera serie cuya
    SeriesDescription lo contenga (sin distinguir mayúsculas). Si no, la mejor según `_pet_score`.
    CT: la de más cortes.
    """
    pets = [s for s in series.values() if s.modality == "PT"]
    cts = [s for s in series.values() if s.modality == "CT"]
    if not pets:
        raise ValueError("No se encontró ninguna serie PET (Modality=PT)")
    pet_hint = pet_hint if pet_hint is not None else os.environ.get("PET_SERIES", "")
    pet = None
    if pet_hint:
        matches = [s for s in pets if pet_hint.lower() in describe(s).lower()]
        if matches:
            pet = max(matches, key=_pet_score)
    if pet is None:
        pet = max(pets, key=_pet_score)
    ct = max(cts, key=lambda s: len(s.files)) if cts else None
    return pet, ct


def read_volume(s: Series) -> sitk.Image:
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(reader.GetGDCMSeriesFileNames(str(Path(s.files[0]).parent), s.uid))
    return reader.Execute()


def _parse_time(value: str) -> timedelta:
    """Convierte un TM DICOM (HHMMSS.frac) a timedelta desde medianoche."""
    value = str(value).strip()
    hh, mm = int(value[0:2]), int(value[2:4] or 0)
    ss = float(value[4:] or 0)
    return timedelta(hours=hh, minutes=mm, seconds=ss)


def _seconds_between(start: str, end: str) -> float:
    delta = (_parse_time(end) - _parse_time(start)).total_seconds()
    if delta < 0:  # el estudio cruzó la medianoche
        delta += 24 * 3600
    return delta


def suv_factor(ds: pydicom.Dataset) -> float:
    """Factor que convierte Bq/ml a SUV por peso corporal (SUVbw).

    SUV = actividad [Bq/ml] * peso [g] / dosis decaída al momento de adquisición [Bq].
    Solo usa horas (no fechas), así funciona con estudios anonimizados que conservan las horas.
    """
    units = str(getattr(ds, "Units", "BQML")).upper()
    if units == "GML":  # el equipo ya exporta SUV
        return 1.0
    if units != "BQML":
        raise ValueError(f"Unidades PET no soportadas para SUV: {units}")

    weight_kg = float(getattr(ds, "PatientWeight", 0) or 0)
    if weight_kg <= 0:
        raise ValueError("Falta PatientWeight: no se puede calcular el SUV")

    rp = ds.RadiopharmaceuticalInformationSequence[0]
    dose = float(rp.RadionuclideTotalDose)
    half_life = float(getattr(rp, "RadionuclideHalfLife", F18_HALF_LIFE_S) or F18_HALF_LIFE_S)
    if getattr(rp, "RadiopharmaceuticalStartDateTime", None):
        inj_time = str(rp.RadiopharmaceuticalStartDateTime)[8:]
    else:
        inj_time = str(rp.RadiopharmaceuticalStartTime)

    decay_corr = str(getattr(ds, "DecayCorrection", "START")).upper()
    if decay_corr == "ADMIN":
        elapsed = 0.0  # las imágenes ya están corregidas al momento de inyección
    else:
        acq_time = str(getattr(ds, "SeriesTime", None) or ds.AcquisitionTime)
        elapsed = _seconds_between(inj_time, acq_time)

    decayed_dose = dose * math.exp(-math.log(2) * elapsed / half_life)
    return weight_kg * 1000.0 / decayed_dose


def load_study(dicom_dir: Path, info: dict | None = None) -> tuple[sitk.Image, sitk.Image | None]:
    """Devuelve (PET en SUV, CT remuestreada a la malla del PET o None).

    Si se pasa `info`, se rellena con las series usadas y las PET disponibles.
    """
    all_series = find_series(dicom_dir)
    pet_s, ct_s = pick_pet_ct(all_series)
    if info is not None:
        info["serie_pet"] = describe(pet_s)
        info["serie_ct"] = describe(ct_s) if ct_s else ""
        info["series_pet_disponibles"] = sorted(
            f"{describe(s)} ({len(s.files)} cortes)" for s in all_series.values() if s.modality == "PT")
    pet = sitk.Cast(read_volume(pet_s), sitk.sitkFloat32) * suv_factor(pet_s.first)
    ct = None
    if ct_s is not None:
        ct = sitk.Resample(
            sitk.Cast(read_volume(ct_s), sitk.sitkFloat32), pet, sitk.Transform(),
            sitk.sitkLinear, -1024.0, sitk.sitkFloat32,
        )
    return pet, ct


def to_numpy(img: sitk.Image) -> np.ndarray:
    return sitk.GetArrayFromImage(img)  # (z, y, x)
