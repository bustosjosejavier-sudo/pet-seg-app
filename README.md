# Segmentación automática de lesiones en PET/CT

Aplicación web para segmentar lesiones en estudios PET/CT con ¹⁸F-FDG y calcular métricas
cuantitativas (MTV, TLG, SUVmax, número de lesiones).

> **Herramienta de investigación. No apta para diagnóstico.** Para uso clínico hace falta
> validación y la aprobación regulatoria correspondiente como software médico (en Argentina, ANMAT).

## Arquitectura

```
Hospital                                   Nube
┌──────────────────────────┐    HTTPS    ┌──────────────────────────────────────────┐
│ DICOM del PACS           │             │ Backend FastAPI (backend/app)            │
│   │                      │             │  1. re-anonimiza (segunda barrera)       │
│   ▼                      │   .zip      │  2. DICOM → NIfTI, PET en SUVbw          │
│ tools/anonymize_local.py ├────────────►│  3. segmentación (nnU-Net o umbral)      │
│  (seudónimos, sin fechas)│             │  4. métricas por lesión                  │
│ correspondencias.csv     │◄────────────┤  5. borra los DICOM; guarda NIfTI+JSON   │
│ (NO sale del hospital)   │  visor web  │ Frontend (frontend/) con visor NiiVue    │
└──────────────────────────┘             └──────────────────────────────────────────┘
```

| Módulo | Qué hace |
|---|---|
| `backend/app/dicom_io.py` | Agrupa series, elige PET y CT, convierte a SUV por peso corporal y remuestrea la CT a la malla del PET |
| `backend/app/anonymize.py` | Elimina identificadores y fechas, conserva horas/peso/dosis (necesarios para el SUV), seudónimo estable por paciente |
| `backend/app/inference.py` | Motor `nnunet` (nnU-Net v2, canales CT+PET como en autoPET) o `threshold` (umbral SUV, solo para pruebas) |
| `backend/app/metrics.py` | Componentes conexas 3D: volumen, SUVmax, SUVmean y TLG por lesión, más totales |
| `backend/app/main.py` | API: `POST /api/studies`, `GET /api/studies/{id}`, `GET /api/studies/{id}/{pet,ct,mask}`, `DELETE` |
| `frontend/index.html` | Subida del estudio, visor PET/CT con la máscara superpuesta, tabla de lesiones |
| `tools/anonymize_local.py` | Anonimizador que se ejecuta en el hospital antes de subir nada |

## Puesta en marcha (local, sin GPU)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r backend/requirements-dev.txt
cd backend && pytest -q && cd ..          # pruebas con un estudio sintético
uvicorn app.main:app --app-dir backend --reload
# abrir http://localhost:8000
```

Anonimizar estudios reales antes de subirlos:

```bash
python tools/anonymize_local.py /ruta/dicom_pacs /ruta/anonimizados --salt "frase secreta" --zip
```

Sube a la web los `.zip` de `/ruta/anonimizados/<código>/`. Nunca subas `correspondencias.csv`.

## Con nnU-Net (GPU)

```bash
docker build -f Dockerfile.gpu -t pet-seg-gpu .
docker run --gpus all -p 8000:8000 -v $PWD/models:/models -v $PWD/data:/data \
  -e NNUNET_MODEL_DIR=/models/<carpeta_del_modelo> -e NNUNET_FOLDS=0,1,2,3,4 \
  -e ANON_SALT="..." pet-seg-gpu
```

Variables: `SEG_ENGINE` (`nnunet` | `threshold`), `NNUNET_MODEL_DIR`, `NNUNET_FOLDS`,
`NNUNET_CHECKPOINT`, `NNUNET_CHANNELS` (por defecto `ct,pet`), `SUV_THRESHOLD`, `DATA_DIR`, `ANON_SALT`.

## Plan de trabajo con los datos propios (≈1.000 estudios FDG, sin contornos)

1. **Modelo inicial**: nnU-Net entrenado en el conjunto público autoPET (FDG PET/CT, >1.000 estudios
   anotados). Usar pesos publicados por los participantes del reto (verificar licencia) o entrenar
   uno propio con autoPET.
2. **Pre-anotación**: pasar los 1.000 estudios por el modelo para obtener contornos preliminares.
3. **Revisión médica**: un médico nuclear corrige 100–200 estudios (con 3D Slicer, o con la
   edición en el visor web cuando se añada).
4. **Ajuste fino** del modelo con esos estudios corregidos y validación en un conjunto reservado
   (Dice, detección por lesión, error de MTV).
5. **Despliegue en la nube** con GPU bajo demanda para inferencia.

## Pendiente

- Edición manual de la máscara en el visor y guardado de correcciones.
- Exportar DICOM-SEG e informe PDF.
- Autenticación de usuarios y HTTPS (detrás de un proxy o servicio gestionado).
- Exclusión de captación fisiológica con segmentación de órganos (TotalSegmentator / MOOSE).
- Cola de trabajos (p. ej. Celery/Redis) si se procesan varios estudios a la vez.
- Servir NiiVue desde el propio servidor en vez de un CDN.

## Referencias

- Shiyam Sundar L.K. et al., *Extracting value from total-body PET/CT image data – the emerging
  role of artificial intelligence*, Cancer Imaging 2024; 24:51.
- Isensee F. et al., nnU-Net. Nature Methods 2021.
- Reto autoPET: https://autopet.grand-challenge.org
