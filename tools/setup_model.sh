#!/usr/bin/env bash
# Instala el modelo ganador de autoPET III (equipo LesionTracer, DKFZ) para usarlo con la app.
#   - Código: https://github.com/MIC-DKFZ/autopet-3-submission (Apache-2.0). Trae su propio
#     paquete nnunetv2 con la clase autoPET3_Trainer, necesaria para cargar los pesos.
#   - Pesos: https://zenodo.org/records/14007247 (CC BY 4.0, 3,8 GB, 5 folds).
#     Hay que citar: Rokuss M. et al., "From FDG to PSMA: A Hitchhiker's Guide to Multitracer,
#     Multicenter Lesion Segmentation in PET/CT Imaging", arXiv:2409.09478.
#
# Uso:  bash tools/setup_model.sh [carpeta_destino]   (por defecto ./models)
# Requiere: Python 3.10+ con PyTorch y CUDA ya instalados, git, curl, unzip.
set -euo pipefail

DEST="${1:-models}"
ZIP_URL="https://zenodo.org/records/14007247/files/autoPET-3-LesionTracer.zip?download=1"
ZIP_MD5="566016409b0bd14770c0b57c1f2873f1"
CODE_URL="https://github.com/MIC-DKFZ/autopet-3-submission.git"

mkdir -p "$DEST"
if [ ! -d "$DEST/autopet-3-submission" ]; then
  git clone --depth 1 "$CODE_URL" "$DEST/autopet-3-submission"
fi
pip install -e "$DEST/autopet-3-submission"

ZIP="$DEST/autoPET-3-LesionTracer.zip"
if [ ! -f "$ZIP" ]; then
  echo "Descargando pesos (3,8 GB)..."
  curl -L --fail -o "$ZIP" "$ZIP_URL"
fi
echo "$ZIP_MD5  $ZIP" | md5sum -c -
unzip -n -q "$ZIP" -d "$DEST/autoPET-3-LesionTracer"

# Busca la carpeta del modelo (la que contiene dataset.json, plans.json y fold_*).
MODEL_DIR=$(dirname "$(find "$DEST/autoPET-3-LesionTracer" -name plans.json | head -1)")
echo
echo "Modelo listo en: $MODEL_DIR"
ls "$MODEL_DIR"
echo
echo "Para usarlo:"
echo "  export SEG_ENGINE=nnunet NNUNET_MODEL_DIR=$MODEL_DIR"
echo "  export nnUNet_raw=/tmp nnUNet_preprocessed=/tmp nnUNet_results=$DEST"
echo "Comprueba en $MODEL_DIR/dataset.json qué valor tiene la etiqueta de lesión"
echo "(NNUNET_LESION_LABEL, por defecto 1) y el orden de canales (por defecto 0=CT, 1=PET)."
