"""API web: subir estudio DICOM anonimizado (zip), segmentar y devolver máscara y métricas."""
from __future__ import annotations

import json
import os
import shutil
import uuid
import zipfile
from pathlib import Path

import pydicom
import SimpleITK as sitk
from fastapi import BackgroundTasks, FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import dicom_io, inference, metrics
from .anonymize import anonymize_dataset

DATA_DIR = Path(os.environ.get("DATA_DIR", "/tmp/pet-seg-data"))
ANON_SALT = os.environ.get("ANON_SALT", "cambiar-esta-sal")
FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"

app = FastAPI(title="Segmentación de lesiones PET",
              description="Herramienta de investigación. No apta para diagnóstico.")


def _study_dir(study_id: str) -> Path:
    d = DATA_DIR / study_id
    if not d.is_dir():
        raise HTTPException(404, "Estudio no encontrado")
    return d


def _set_status(d: Path, **kw) -> None:
    status_file = d / "status.json"
    status = json.loads(status_file.read_text()) if status_file.exists() else {}
    status.update(kw)
    status_file.write_text(json.dumps(status, indent=2, ensure_ascii=False))


def _process(d: Path) -> None:
    try:
        _set_status(d, state="procesando")
        dicom_dir = d / "dicom"
        # Segunda barrera de anonimización (la primera debe ser en el hospital).
        for f in dicom_dir.rglob("*"):
            if f.is_file():
                try:
                    ds = pydicom.dcmread(f)
                except Exception:
                    f.unlink()
                    continue
                anonymize_dataset(ds, ANON_SALT).save_as(f)
        pet, ct = dicom_io.load_study(dicom_dir)
        sitk.WriteImage(pet, str(d / "pet_suv.nii.gz"))
        if ct is not None:
            sitk.WriteImage(ct, str(d / "ct.nii.gz"))
        mask = inference.segment(pet, ct)
        sitk.WriteImage(mask, str(d / "mask.nii.gz"))
        result = metrics.lesion_metrics(dicom_io.to_numpy(pet), inference.as_array(mask),
                                        pet.GetSpacing())
        result["engine"] = inference.ENGINE
        (d / "metrics.json").write_text(json.dumps(result, indent=2))
        shutil.rmtree(dicom_dir, ignore_errors=True)  # no guardamos los DICOM originales
        _set_status(d, state="listo", has_ct=ct is not None)
    except Exception as e:  # noqa: BLE001
        _set_status(d, state="error", error=str(e))


@app.post("/api/studies")
async def upload_study(file: UploadFile, background: BackgroundTasks):
    if not (file.filename or "").lower().endswith(".zip"):
        raise HTTPException(400, "Sube un .zip con las series DICOM PET y CT")
    study_id = uuid.uuid4().hex
    d = DATA_DIR / study_id
    (d / "dicom").mkdir(parents=True)
    zpath = d / "upload.zip"
    with zpath.open("wb") as out:
        shutil.copyfileobj(file.file, out)
    with zipfile.ZipFile(zpath) as z:
        for member in z.infolist():
            target = (d / "dicom" / member.filename).resolve()
            if not str(target).startswith(str((d / "dicom").resolve())):
                raise HTTPException(400, "Zip con rutas no válidas")
        z.extractall(d / "dicom")
    zpath.unlink()
    _set_status(d, state="en cola")
    background.add_task(_process, d)
    return {"id": study_id}


@app.get("/api/studies/{study_id}")
def get_status(study_id: str):
    d = _study_dir(study_id)
    status = json.loads((d / "status.json").read_text())
    if (d / "metrics.json").exists():
        status["metrics"] = json.loads((d / "metrics.json").read_text())
    return status


@app.get("/api/studies/{study_id}/{name}")
def get_volume(study_id: str, name: str):
    allowed = {"pet": "pet_suv.nii.gz", "ct": "ct.nii.gz", "mask": "mask.nii.gz"}
    if name not in allowed:
        raise HTTPException(404)
    f = _study_dir(study_id) / allowed[name]
    if not f.exists():
        raise HTTPException(404, "Aún no disponible")
    return FileResponse(f, media_type="application/gzip", filename=f"{name}.nii.gz")


@app.delete("/api/studies/{study_id}")
def delete_study(study_id: str):
    shutil.rmtree(_study_dir(study_id))
    return {"deleted": study_id}


if FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
