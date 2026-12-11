"""Anonimización DICOM.

Se usa en dos sitios:
- `tools/anonymize_local.py`, que se ejecuta dentro del hospital ANTES de subir nada a la nube.
- El backend la vuelve a aplicar al recibir un estudio, como segunda barrera.

Conserva lo imprescindible para el SUV (peso, dosis, horas de inyección y adquisición, vida media)
y elimina identificadores directos, fechas y texto libre. Revísalo con tu comité de protección de
datos antes de usarlo con pacientes reales.
"""
from __future__ import annotations

import hashlib

import pydicom
from pydicom.uid import generate_uid

# Atributos que se borran (vacían) por contener identificadores directos o indirectos.
REMOVE = [
    "PatientName", "PatientID", "OtherPatientIDs", "OtherPatientNames", "OtherPatientIDsSequence",
    "PatientBirthDate", "PatientBirthTime", "PatientAddress", "PatientTelephoneNumbers",
    "PatientMotherBirthName", "MilitaryRank", "EthnicGroup", "PatientComments", "MedicalRecordLocator",
    "ReferringPhysicianName", "PerformingPhysicianName", "OperatorsName", "PhysiciansOfRecord",
    "NameOfPhysiciansReadingStudy", "RequestingPhysician", "InstitutionName", "InstitutionAddress",
    "InstitutionalDepartmentName", "StationName", "DeviceSerialNumber", "AccessionNumber",
    "StudyID", "StudyDescription", "RequestAttributesSequence", "AdmittingDiagnosesDescription",
    "AdditionalPatientHistory", "ImageComments", "FrameComments",
]
# Fechas: se borran. Las horas se conservan (necesarias para el decaimiento del SUV).
DATES = ["StudyDate", "SeriesDate", "AcquisitionDate", "ContentDate", "InstanceCreationDate"]
UID_TAGS = ["StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID", "FrameOfReferenceUID",
            "MediaStorageSOPInstanceUID"]


def pseudonym(patient_id: str, salt: str) -> str:
    """Seudónimo estable: el mismo paciente da siempre el mismo código con la misma sal."""
    return "P" + hashlib.sha256((salt + patient_id).encode()).hexdigest()[:12].upper()


def _new_uid(old: str, salt: str) -> str:
    # UID determinista para que las referencias entre series sigan siendo coherentes.
    return generate_uid(prefix="2.25.", entropy_srcs=[salt, old])


def anonymize_dataset(ds: pydicom.Dataset, salt: str) -> pydicom.Dataset:
    pid = str(getattr(ds, "PatientID", ""))
    for kw in REMOVE + DATES:
        if kw in ds:
            del ds[kw]
    if "RadiopharmaceuticalInformationSequence" in ds:
        for item in ds.RadiopharmaceuticalInformationSequence:
            if "RadiopharmaceuticalStartDateTime" in item:
                # Se queda solo con la hora: YYYYMMDDHHMMSS -> HHMMSS
                hhmmss = str(item.RadiopharmaceuticalStartDateTime)[8:]
                del item.RadiopharmaceuticalStartDateTime
                if "RadiopharmaceuticalStartTime" not in item:
                    item.RadiopharmaceuticalStartTime = hhmmss
    for kw in UID_TAGS:
        if kw in ds:
            setattr(ds, kw, _new_uid(str(getattr(ds, kw)), salt))
        elif hasattr(ds, "file_meta") and kw in ds.file_meta:
            setattr(ds.file_meta, kw, _new_uid(str(getattr(ds.file_meta, kw)), salt))
    if hasattr(ds, "file_meta") and "MediaStorageSOPInstanceUID" in ds.file_meta and "SOPInstanceUID" in ds:
        ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
    ds.remove_private_tags()
    code = pseudonym(pid, salt)
    ds.PatientName = code
    ds.PatientID = code
    ds.PatientIdentityRemoved = "YES"
    ds.DeidentificationMethod = "pet-seg-app basic profile (fechas eliminadas, horas conservadas)"
    return ds
