"""Genera un estudio PET/CT DICOM sintético con una lesión esférica, para pruebas."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

PET_SOP = "1.2.840.10008.5.1.4.1.1.128"
CT_SOP = "1.2.840.10008.5.1.4.1.1.2"

WEIGHT_KG = 70.0
DOSE_BQ = 300e6
INJ_TIME = "100000"   # 10:00:00
ACQ_TIME = "110000"   # 11:00:00 -> 3600 s de decaimiento


def _slice(modality, sop_class, study_uid, series_uid, for_uid, z_index, z_mm, pixels, spacing,
           slope, intercept, extra):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = sop_class
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID = sop_class
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Modality = modality
    ds.PatientName = "Perez^Juan"
    ds.PatientID = "DNI12345678"
    ds.PatientBirthDate = "19600101"
    ds.InstitutionName = "Hospital Ejemplo"
    ds.StudyDate = ds.SeriesDate = "20261201"
    ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = study_uid, series_uid, for_uid
    ds.InstanceNumber = z_index + 1
    ds.ImagePositionPatient = [0.0, 0.0, float(z_mm)]
    ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    ds.PixelSpacing = [spacing[1], spacing[0]]
    ds.SliceThickness = spacing[2]
    ds.Rows, ds.Columns = pixels.shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 1
    ds.RescaleSlope, ds.RescaleIntercept = slope, intercept
    ds.PixelData = pixels.astype(np.int16).tobytes()
    for k, v in extra.items():
        setattr(ds, k, v)
    return ds


def make_study(root: Path, shape=(20, 32, 32), lesion_suv=10.0, background_suv=1.0,
               lesion_radius_vox=3) -> dict:
    """Escribe PET y CT en `root`. Devuelve datos esperados para las pruebas."""
    z, y, x = shape
    spacing = (4.0, 4.0, 4.0)  # x, y, z en mm
    study, for_uid = generate_uid(), generate_uid()
    zz, yy, xx = np.mgrid[:z, :y, :x]
    c = np.array(shape) // 2
    lesion = ((zz - c[0]) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2) <= lesion_radius_vox ** 2

    decayed = DOSE_BQ * np.exp(-np.log(2) * 3600 / 6586.2)
    bqml_per_suv = decayed / (WEIGHT_KG * 1000)
    suv = np.where(lesion, lesion_suv, background_suv)
    bqml = suv * bqml_per_suv
    slope = float(bqml.max() / 30000)

    rp = Dataset()
    rp.RadionuclideTotalDose = DOSE_BQ
    rp.RadionuclideHalfLife = 6586.2
    rp.RadiopharmaceuticalStartTime = INJ_TIME
    rp.RadiopharmaceuticalStartDateTime = "20261201" + INJ_TIME
    pet_extra = dict(Units="BQML", DecayCorrection="START", PatientWeight=WEIGHT_KG,
                     SeriesTime=ACQ_TIME, AcquisitionTime=ACQ_TIME,
                     RadiopharmaceuticalInformationSequence=Sequence([rp]))
    pet_series, ct_series = generate_uid(), generate_uid()
    (root / "PT").mkdir(parents=True, exist_ok=True)
    (root / "CT").mkdir(parents=True, exist_ok=True)
    for k in range(z):
        _slice("PT", PET_SOP, study, pet_series, for_uid, k, k * spacing[2],
               np.round(bqml[k] / slope), spacing, slope, 0.0, pet_extra
               ).save_as(root / "PT" / f"{k:03d}.dcm", enforce_file_format=True)
        _slice("CT", CT_SOP, study, ct_series, for_uid, k, k * spacing[2],
               np.full((y, x), 1024 + 40), spacing, 1.0, -1024.0, {}
               ).save_as(root / "CT" / f"{k:03d}.dcm", enforce_file_format=True)
    return {"lesion_voxels": int(lesion.sum()), "voxel_ml": float(np.prod(spacing)) / 1000,
            "lesion_suv": lesion_suv}
