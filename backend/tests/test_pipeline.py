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
