import io
import zipfile

import numpy as np
import pydicom
import pytest
from fastapi.testclient import TestClient

from app import dicom_io, inference, metrics
from app.anonymize import anonymize_dataset

from .synthetic import make_study


@pytest.fixture
def study(tmp_path):
    info = make_study(tmp_path / "study")
    return tmp_path / "study", info


def test_suv_conversion(study):
    root, info = study
    pet, ct = dicom_io.load_study(root)
    arr = dicom_io.to_numpy(pet)
    assert arr.max() == pytest.approx(info["lesion_suv"], rel=1e-3)
    assert np.median(arr) == pytest.approx(1.0, rel=1e-3)
    assert ct is not None and dicom_io.to_numpy(ct).mean() == pytest.approx(40, abs=1)


def test_threshold_segmentation_and_metrics(study):
    root, info = study
    pet, ct = dicom_io.load_study(root)
    mask = inference.segment(pet, ct)
    m = metrics.lesion_metrics(dicom_io.to_numpy(pet), inference.as_array(mask), pet.GetSpacing())
    assert m["n_lesions"] == 1
    assert m["mtv_ml"] == pytest.approx(info["lesion_voxels"] * info["voxel_ml"], rel=1e-3)
    assert m["suv_max"] == pytest.approx(10.0, rel=1e-3)
    assert m["tlg"] == pytest.approx(m["mtv_ml"] * 10.0, rel=1e-3)


def test_anonymization_keeps_suv(study):
    root, info = study
    for f in root.rglob("*.dcm"):
        ds = anonymize_dataset(pydicom.dcmread(f), "sal")
        assert "PatientBirthDate" not in ds and "InstitutionName" not in ds and "StudyDate" not in ds
        assert ds.PatientID.startswith("P") and "DNI" not in str(ds.PatientName)
        ds.save_as(f)
    pet, _ = dicom_io.load_study(root)
    assert dicom_io.to_numpy(pet).max() == pytest.approx(info["lesion_suv"], rel=1e-3)


def test_api_end_to_end(study, tmp_path, monkeypatch):
    root, _ = study
    from app import main
    monkeypatch.setattr(main, "DATA_DIR", tmp_path / "data")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for f in root.rglob("*.dcm"):
            z.write(f, f.relative_to(root))
    client = TestClient(main.app)
    r = client.post("/api/studies", files={"file": ("estudio.zip", buf.getvalue(), "application/zip")})
    assert r.status_code == 200
    sid = r.json()["id"]
    s = client.get(f"/api/studies/{sid}").json()
    assert s["state"] == "listo", s
    assert s["metrics"]["n_lesions"] == 1
    assert client.get(f"/api/studies/{sid}/mask").status_code == 200
    assert not (tmp_path / "data" / sid / "dicom").exists()
    assert client.delete(f"/api/studies/{sid}").status_code == 200


def test_small_lesions_flagged_for_review():
    suv = np.ones((20, 20, 20), dtype=np.float32)
    mask = np.zeros_like(suv, dtype=np.uint8)
    mask[2:4, 2:4, 2:4] = 1          # 8 vóxeles de 4 mm = 0,512 ml -> revisar
    mask[10:16, 10:16, 10:16] = 1    # 216 vóxeles = 13,8 ml -> firme
    suv[mask > 0] = 5.0
    m = metrics.lesion_metrics(suv, mask, (4.0, 4.0, 4.0))
    assert m["n_lesions"] == 2 and m["n_revisar"] == 1
    assert m["mtv_ml_sin_revisar"] == pytest.approx(13.824, rel=1e-3)
    assert m["mtv_ml"] == pytest.approx(13.824 + 0.512, rel=1e-3)


def test_pet_series_choice(tmp_path):
    root = tmp_path / "study"
    make_study(root)
    # Añade una segunda serie PET derivada (MIP) con más cortes: no debe elegirse.
    mip = root / "MIP"
    mip.mkdir()
    new_uid = pydicom.uid.generate_uid()
    for i, f in enumerate(sorted((root / "PT").glob("*.dcm")) * 2):
        ds = pydicom.dcmread(f)
        ds.SeriesInstanceUID = new_uid
        ds.SOPInstanceUID = pydicom.uid.generate_uid()
        ds.SeriesDescription = "PET MIP"
        ds.ImageType = ["DERIVED", "SECONDARY"]
        ds.save_as(mip / f"{i:03d}.dcm")
    for f in (root / "PT").glob("*.dcm"):
        ds = pydicom.dcmread(f)
        ds.SeriesDescription = "PET AC"
        ds.save_as(f)
    info = {}
    dicom_io.load_study(root, info)
    assert info["serie_pet"] == "PET AC"
    assert len(info["series_pet_disponibles"]) == 2
    s = dicom_io.find_series(root)
    pet, _ = dicom_io.pick_pet_ct(s, pet_hint="mip")
    assert dicom_io.describe(pet) == "PET MIP"
