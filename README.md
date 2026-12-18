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

## Modelo: nnU-Net ganador de autoPET III

Se usa el modelo del equipo LesionTracer (DKFZ), ganador de autoPET III. Está entrenado con
FDG y PSMA, y en el conjunto de prueba del reto obtuvo un Dice de ≈0,77 en FDG.

- Código: [MIC-DKFZ/autopet-3-submission](https://github.com/MIC-DKFZ/autopet-3-submission) (Apache-2.0).
- Pesos: [zenodo.org/records/14007247](https://zenodo.org/records/14007247) (CC BY 4.0, 3,8 GB, 5 folds).
- Cita: Rokuss M. et al., [arXiv:2409.09478](https://arxiv.org/abs/2409.09478).
- Entrada: canal 0 = CT remuestreada al PET, canal 1 = PET en SUV (lo hace `dicom_io.py`).
- Hardware: GPU NVIDIA con CUDA. Recomendamos 24 GB; con menos memoria puede funcionar, pero más lento.

### Prueba con 5 a 10 estudios propios (en la máquina con GPU)

```bash
# 1. En el hospital: anonimizar
python tools/anonymize_local.py /ruta/dicom /ruta/anonimizados --salt "frase secreta"

# 2. En la máquina con GPU: instalar el modelo (una vez)
pip install -r backend/requirements-gpu.txt
bash tools/setup_model.sh models          # imprime la carpeta del modelo
export SEG_ENGINE=nnunet NNUNET_MODEL_DIR=<carpeta impresa>
export nnUNet_raw=/tmp nnUNet_preprocessed=/tmp nnUNet_results=models

# 3. Segmentar en lote
python tools/batch_predict.py /ruta/anonimizados /ruta/resultados
```

`resultados/resumen.csv` tiene una fila por estudio (lesiones, MTV, TLG, SUVmax, tiempo), con una
columna `revision_medica` vacía para que el médico la complete. Por cada estudio se generan
`mip.png` (MIP con la máscara en verde) y los NIfTI, que se pueden abrir y corregir en 3D Slicer.

En qué fijarse durante la revisión: lesiones que el modelo no detectó, captación fisiológica
marcada como lesión (cerebro, corazón, riñones, vejiga, grasa parda) y bordes demasiado amplios
o demasiado ajustados.

### Docker con GPU

```bash
docker build -f Dockerfile.gpu -t pet-seg-gpu .
docker run --gpus all -p 8000:8000 -v $PWD/models:/models -v $PWD/data:/data \
  -e NNUNET_MODEL_DIR=/models/<carpeta_del_modelo> -e ANON_SALT="..." pet-seg-gpu
```

Variables: `SEG_ENGINE` (`nnunet` | `threshold`), `NNUNET_MODEL_DIR`, `NNUNET_FOLDS` (por defecto
`auto` = todos), `NNUNET_CHECKPOINT`, `NNUNET_CHANNELS` (por defecto se lee de `dataset.json`, si
no `ct,pet`), `NNUNET_LESION_LABEL` (por defecto 1), `SUV_THRESHOLD`, `DATA_DIR`, `ANON_SALT`,
`PET_SERIES` (texto que debe contener la SeriesDescription del PET a usar, p. ej. `AC`; si no,
se prefiere la serie original con corrección de atenuación y más cortes), `REVIEW_MAX_ML`
(lesiones menores se marcan "revisar", por defecto 1 ml).

## Plan de trabajo con los datos propios (≈1.000 estudios FDG, sin contornos)

1. **Modelo inicial**: nnU-Net ganador de autoPET III (ver arriba). Probarlo primero con 5 a 10
   estudios propios para ver cómo funciona con nuestro escáner.
2. **Pre-anotación**: pasar los 1.000 estudios por el modelo para obtener contornos preliminares.
3. **Revisión médica**: un médico nuclear corrige 100–200 estudios (con 3D Slicer, o con la
   edición en el visor web cuando se añada).
4. **Ajuste fino** del modelo con esos estudios corregidos y validación en un conjunto reservado
   (Dice, detección por lesión, error de MTV).
5. **Despliegue en la nube** con GPU bajo demanda para inferencia.

## Resultados de la primera prueba (10 pacientes propios, 17/12/2026)

Modelo autoPET III sin ajustar, comparado con los informes médicos:
- Pacientes positivos detectados: 6/6 (incluye lesiones con SUVmax 2,2 y 3,2).
- Pacientes negativos sin falsos positivos: 2/4.
- 4 falsos positivos, todos < 1 ml → se marcan "revisar" en vez de borrarse (hay lesiones reales
  con SUV bajo, así que no se filtra por SUV).
- Punto débil: tumor de pared vesical apenas detectado.
- SUV calculado validado contra el del equipo (4,5 = 4,5).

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
