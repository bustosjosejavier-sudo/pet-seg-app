#!/usr/bin/env python3
"""Segmenta en lote estudios ya anonimizados y genera un resumen para revisión médica.

Uso (en la máquina con GPU, con el modelo instalado por tools/setup_model.sh):
    SEG_ENGINE=nnunet NNUNET_MODEL_DIR=models/<carpeta> \
        python tools/batch_predict.py /ruta/anonimizados /ruta/resultados

Entrada: la carpeta de salida de tools/anonymize_local.py (<código>/<estudio>/{PT,CT}/...).
Salida, por estudio: pet_suv.nii.gz, ct.nii.gz, mask.nii.gz, metrics.json y mip.png
(proyección de máxima intensidad del PET con la máscara en verde, para revisar rápido).
Además, resumen.csv con una fila por estudio.
Abre los NIfTI en 3D Slicer o ITK-SNAP para corregir los contornos.
"""
from __future__ import annotations

import csv
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app import inference, pipeline  # noqa: E402


def find_studies(root: Path) -> list[Path]:
    """Carpetas que contienen una subcarpeta PT (estructura del anonimizador)."""
    return sorted({p.parent for p in root.rglob("PT") if p.is_dir()})


def save_mip(out_dir: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    pet = sitk.GetArrayFromImage(sitk.ReadImage(str(out_dir / "pet_suv.nii.gz")))
    mask = sitk.GetArrayFromImage(sitk.ReadImage(str(out_dir / "mask.nii.gz")))
    sp = sitk.ReadImage(str(out_dir / "pet_suv.nii.gz")).GetSpacing()
    fig, axes = plt.subplots(1, 2, figsize=(8, 8))
    for ax, axis, title in [(axes[0], 1, "coronal"), (axes[1], 2, "sagital")]:
        mip = np.flipud(pet.max(axis=axis))
        mmip = np.flipud(mask.max(axis=axis))
        aspect = sp[2] / (sp[0] if axis == 1 else sp[1])
        ax.imshow(mip, cmap="gray_r", vmin=0, vmax=8, aspect=aspect)
        if mmip.any():
            ax.contour(mmip, levels=[0.5], colors="lime", linewidths=0.8)
        ax.set_title(f"MIP {title} (SUV 0-8)")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / "mip.png", dpi=100)
    plt.close(fig)


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    studies = find_studies(src)
    print(f"{len(studies)} estudios encontrados. Motor: {inference.ENGINE}")
    rows = []
    for i, study in enumerate(studies, 1):
        name = f"{study.parent.name}_{study.name[-8:]}"
        out = dst / name
        t0 = time.time()
        try:
            m = pipeline.run(study, out)
            save_mip(out)
            row = {"estudio": name, "estado": "ok", "n_lesiones": m["n_lesions"],
                   "n_revisar": m["n_revisar"], "mtv_ml": m["mtv_ml"],
                   "mtv_ml_sin_revisar": m["mtv_ml_sin_revisar"], "tlg": m["tlg"],
                   "suv_max": m["suv_max"], "tiene_ct": m["has_ct"],
                   "serie_pet": m.get("serie_pet", ""),
                   "n_series_pet": len(m.get("series_pet_disponibles", []))}
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            row = {"estudio": name, "estado": f"error: {e}"}
        row["segundos"] = round(time.time() - t0, 1)
        rows.append(row)
        print(f"[{i}/{len(studies)}] {name}: {row['estado']} ({row['segundos']} s)")

    dst.mkdir(parents=True, exist_ok=True)
    fields = ["estudio", "estado", "n_lesiones", "n_revisar", "mtv_ml", "mtv_ml_sin_revisar", "tlg",
              "suv_max", "tiene_ct", "serie_pet", "n_series_pet", "segundos", "revision_medica"]
    with (dst / "resumen.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"Resumen en {dst / 'resumen.csv'}")


if __name__ == "__main__":
    main()
