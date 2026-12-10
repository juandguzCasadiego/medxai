# MedXAI: Clasificación de imágenes médicas con explicabilidad (Grad-CAM)

Clasificador CNN (transfer learning desde ImageNet) para **dermatoscopia (HAM10000 / ISIC 2018)** o
**radiografía de tórax (NIH ChestX-ray14)**, con **Grad-CAM implementado desde cero** y tres
pruebas cuantitativas de qué tan confiable es la explicación:

| Prueba | Qué responde | Referencia |
|---|---|---|
| Curva de borrado (deletion AUC) vs. orden aleatorio | ¿Las regiones resaltadas son realmente las que usa el modelo? | Petsiuk et al., 2018 |
| Aleatorización de parámetros (Spearman) | ¿El mapa depende de lo aprendido o es solo un detector de bordes? | Adebayo et al., 2018 |
| Pointing game / energía en la máscara (opcional) | ¿El mapa cae sobre la lesión anotada por un experto? | Zhang et al., 2018 |

## Estructura
```
src/data.py       # carga, splits sin fuga (por lesión / por paciente), aumentos, pesos de clase
src/model.py      # DenseNet-121, ResNet-50/18, EfficientNet-B0 con interfaz común para Grad-CAM
src/train.py      # entrenamiento (AdamW + OneCycle, AMP, early stopping por AUC macro)
src/gradcam.py    # Grad-CAM + deletion + sanity check + pointing game
src/evaluate.py   # métricas en test, ROC, matriz de confusión, galería Grad-CAM, métricas XAI
scripts/make_synthetic.py   # datos falsos con la misma estructura para probar el pipeline
notebooks/colab_medxai.ipynb
```

## Inicio rápido (Google Colab, GPU T4 gratis)
Abre `notebooks/colab_medxai.ipynb` en Colab y sigue las celdas. Resumen:

```bash
pip install -r requirements.txt
# HAM10000 desde Kaggle (~3 GB). Necesitas tu kaggle.json.
kaggle datasets download -d kmader/skin-cancer-mnist-ham10000 -p data/ham10000 --unzip

python -m src.train    --dataset ham10000 --data-root data/ham10000 --arch densenet121 --epochs 25 --out runs/ham_dn121
python -m src.evaluate --ckpt runs/ham_dn121/best.pt
```
Tiempo aproximado en una T4: ~2-3 min por época con DenseNet-121 a 224 px.

### ChestX-ray14
Son ~112 k imágenes (~42 GB). En Colab conviene descargar solo algunos `images_XXX.tar.gz`
más `Data_Entry_2017.csv` y `test_list.txt`; el código descarta solo las filas sin imagen.
Usa `--max-train` para limitar el tamaño del entrenamiento.

```bash
python -m src.train --dataset chestxray14 --data-root data/cxr14 --arch densenet121 --epochs 10 --max-train 30000 --out runs/cxr_dn121
```

### Máscaras para el pointing game (HAM10000)
Las segmentaciones de lesión de HAM10000 se publicaron después del dataset (Tschandl et al.).
Descomprímelas en una carpeta y pásala con `--masks-dir`; se buscan archivos `ISIC_XXXXXXX_segmentation.png`.

## Decisiones metodológicas (y por qué importan)
- **Sin fuga de datos**: HAM10000 tiene varias fotos por lesión y ChestX-ray14 varias por paciente.
  Dividir por imagen infla las métricas. Aquí se divide por `lesion_id` / `Patient ID` y hay un
  `assert` que lo verifica.
- **Desbalance**: `nv` es ~67 % de HAM10000. Se usa pérdida ponderada y se reportan *balanced accuracy*,
  F1 macro y AUC macro, no solo exactitud.
- **Aumentos con sentido clínico**: en dermatoscopia se permiten flips/rotaciones; en tórax **no** se
  voltea horizontalmente (lateralidad anatómica).
- **Grad-CAM sobre el logit** de la clase (antes de softmax), como en el paper original. En HAM se
  explica la clase *predicha*; la galería mezcla aciertos y errores para ver *por qué* se equivoca.

## Prueba sin datos reales
```bash
python scripts/make_synthetic.py --out /tmp/synth --n 700
python -m src.train --dataset ham10000 --data-root /tmp/synth/ham10000 --arch resnet18 --no-pretrained --img-size 96 --epochs 12 --lr 2e-3 --out /tmp/runs/ham
python -m src.evaluate --ckpt /tmp/runs/ham/best.pt --masks-dir /tmp/synth/ham10000_masks
```
La clase está codificada en una figura de posición aleatoria, así que el Grad-CAM debería caer sobre ella.

## Aviso
Proyecto académico. No es un dispositivo médico ni debe usarse para decisiones clínicas.
