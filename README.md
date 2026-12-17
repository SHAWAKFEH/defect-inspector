# Defect Inspector

![CI](https://github.com/SHAWAKFEH/defect-inspector/actions/workflows/ci.yml/badge.svg)

A visual quality inspection service: upload a photo of a cast metal part, get **OK** or **DEFECT**.
Built end to end like a production ML service: leakage-free data split, a transfer-learning baseline,
a business-driven decision threshold, a FastAPI service, Docker, and CI on every push.

## Results (held-out test set, 195 images)

| Metric | Value |
|---|---|
| Recall (DEFECT): defects caught | **117 / 117 (1.000)** |
| Precision (DEFECT) | 0.914 |
| False alarms (good parts flagged) | 11 / 78 |
| Accuracy | 0.944 (majority-class baseline: 0.60) |

In quality inspection, a missed defect reaches a customer, while a false alarm only costs a second look.
So the decision threshold was chosen on the validation set to catch at least 99% of defects,
then evaluated **once** on the untouched test set.

With 0 misses out of 117 defects, the true miss rate is below about 2.6% at 95% confidence (rule of three).
The dataset is about 60% defective, far above a real production line, so precision would be lower in practice.

## How it works

```
photo ──▶ ResNet-18 (pretrained, frozen) ──▶ 512 features ──▶ logistic regression ──▶ probability ──▶ threshold ──▶ OK / DEFECT
```

- **Features:** a ResNet-18 pretrained on ImageNet, with its final layer removed, turns each image into 512 numbers.
- **Classifier:** standardized features + logistic regression (scikit-learn pipeline).
- **Decision:** a DEFECT probability threshold tuned for recall, stored with the model.

## Data and the leakage decision

Dataset: [casting product image data for quality inspection](https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product) (Kaggle).

The download contains 1,300 original photos and 7,348 resized, augmented copies with a provided train/test split.
Augmented copies of the same part on both sides of a split would inflate test scores, and the provided split
could not be verified to prevent this. So this project uses only the **1,300 originals**, with its own
**stratified 70/15/15 split** (910 / 195 / 195, fixed seed for reproducibility). Tests check that no image
appears in two splits.

## Project structure

```
defect_inspector/   package: data, features, metrics, predictor, api
scripts/            make_splits, extract_features, train, evaluate
tests/              27 pytest tests (no dataset needed: fakes and temp files)
models/             inspector.joblib: classifier + threshold served by the API
Dockerfile          production image (CPU PyTorch, non-root user)
.github/workflows/  CI: tests, then Docker build
```

## Run the API with Docker

```bash
docker build -t defect-inspector .
docker run --rm -p 8000:8000 defect-inspector
```

Then open http://127.0.0.1:8000/docs, or call it directly:

```bash
curl -F "file=@path/to/part.jpeg" http://127.0.0.1:8000/predict
# {"label": "DEFECT", "defect_probability": 0.97, "threshold": 0.061}
```

## Develop locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
pytest
```

Retrain from scratch (after downloading the dataset into `data/raw/`):

```bash
python -m scripts.make_splits
python -m scripts.extract_features
python -m scripts.train
python -m scripts.evaluate
```

## Next steps

- Fine-tune the network (CNN, then a Vision Transformer) to reduce false alarms at the same recall.
- Track experiments and models with MLflow instead of storing the model in Git.
- Monitor the defect rate and input drift in production.
- Defect localization heatmaps (Grad-CAM).