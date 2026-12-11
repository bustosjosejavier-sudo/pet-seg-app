#!/usr/bin/env python3
"""Anonimiza una carpeta de estudios DICOM DENTRO del hospital, antes de subirlos a la nube.

Uso:
    python tools/anonymize_local.py ENTRADA SALIDA --salt "<frase secreta del hospital>" [--zip]

- Genera un seudónimo estable por paciente (la misma sal da el mismo código), para poder enlazar
  estudios de seguimiento sin guardar el nombre ni el DNI.
- Guarda en SALIDA/correspondencias.csv la tabla código -> PatientID original. ESE FICHERO NO DEBE
  SALIR DEL HOSPITAL.
- Con --zip crea un .zip por estudio listo para subir a la app web.
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

import pydicom

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.anonymize import anonymize_dataset, pseudonym  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("entrada", type=Path)
    ap.add_argument("salida", type=Path)
    ap.add_argument("--salt", required=True, help="Frase secreta; guárdala, la necesitas para seguimientos")
    ap.add_argument("--zip", action="store_true", help="Crear un .zip por estudio")
    args = ap.parse_args()

    mapping: dict[str, str] = {}
    n = 0
    for f in sorted(args.entrada.rglob("*")):
        if not f.is_file():
            continue
        try:
            ds = pydicom.dcmread(f)
        except Exception:
            continue
        pid = str(getattr(ds, "PatientID", ""))
        code = pseudonym(pid, args.salt)
        mapping[code] = pid
        study = anonymize_dataset(ds, args.salt).StudyInstanceUID
        out = args.salida / code / study / str(ds.Modality) / f"{ds.SOPInstanceUID}.dcm"
        out.parent.mkdir(parents=True, exist_ok=True)
        ds.save_as(out)
        n += 1

    args.salida.mkdir(parents=True, exist_ok=True)
    with (args.salida / "correspondencias.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["codigo", "patient_id_original"])
        w.writerows(sorted(mapping.items()))

    if args.zip:
        for study_dir in args.salida.glob("*/*/"):
            if study_dir.is_dir():
                shutil.make_archive(str(study_dir), "zip", study_dir)
    print(f"{n} ficheros anonimizados de {len(mapping)} pacientes en {args.salida}")
    print("IMPORTANTE: correspondencias.csv no debe salir del hospital.")


if __name__ == "__main__":
    main()
