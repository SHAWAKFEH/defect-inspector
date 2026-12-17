# Defect Inspector

![CI](https://github.com/SHAWAKFEH/defect-inspector/actions/workflows/ci.yml/badge.svg)

**🚀 Live demo: [defect-inspector.onrender.com](https://defect-inspector.onrender.com)** (free hosting: the first visit after a quiet period takes about a minute to wake up)

A visual quality inspection service: drop in a photo of a cast metal part, get **Pass** or **Reject**.
Built end to end like a production ML service: a leakage-free data split, a transfer-learning baseline,
a decision threshold set by business cost, a web interface and API, Docker, and CI on every push.

<p>
  <img src="docs/images/web-ui-pass.png" alt="Web interface showing a Pass verdict" width="49%">
  <img src="docs/images/web-ui-reject.png" alt="Web interface showing a Reject verdict" width="49%">
</p>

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

<img src="docs/images/confusion_matrix.png" alt="Confusion matrix on the test set" width="420">

## How it works

```mermaid
flowchart LR
    A[Part photo] --> B[ResNet-18<br/>pretrained, frozen]
    B --> C[512 features]
    C --> D[Scaler +<br/>logistic regression]
    D --> E{DEFECT probability<br/>at least 0.061?}
    E -- yes --> F[Reject]
    E -- no --> G[Pass]
```

- **Features:** a ResNet-18 pretrained on ImageNet, with its final layer removed, turns each image into 512 numbers.
- **Classifier:** standardized features + logistic regression (scikit-learn pipeline).
- **Decision:** a DEFECT probability threshold tuned for recall, stored with the model.
- **Serving:** the web interface and the API use the same preprocessing and saved bundle as training.

## Data and the leakage decision

![Examples of good and defective parts from the test set](docs/images/samples.png)

Dataset: [casting product image data for quality inspection](https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product)
by Ravirajsinh Dabhi, licensed under [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).
The example photos above and in the screenshots are from this dataset, shown unmodified (only resized for display).
This project and its live demo are non-commercial, for learning and demonstration.

The download contains 1,300 original photos and 7,348 resized, augmented copies with a provided train/test split.
Augmented copies of the same part on both sides of a split would inflate test scores, and the provided split
could not be verified to prevent this. So this project uses only the **1,300 originals**, with its own
**stratified 70/15/15 split** (910 / 195 / 195, fixed seed for reproducibility). Tests check that no image
appears in two splits.

## Project structure

```
defect_inspector/   package: data, features, metrics, predictor, API, web page (static/)
scripts/            make_splits, extract_features, train, evaluate, make_figures
tests/              29 pytest tests (no dataset needed: fakes and temp files)
models/             inspector.joblib: classifier + threshold served by the API
docs/images/        README figures
Dockerfile          production image (CPU PyTorch, non-root user)
.github/workflows/  CI: tests, then Docker build
```

## Run it with Docker

```bash
docker build -t defect-inspector .
docker run --rm -p 8000:8000 defect-inspector
```

- Web interface: http://127.0.0.1:8000/
- API documentation: http://127.0.0.1:8000/docs

Or call the API directly:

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
uvicorn defect_inspector.api:app --reload
```

Retrain from scratch (after downloading the dataset into `data/raw/`):

```bash
python -m scripts.make_splits
python -m scripts.extract_features
python -m scripts.train
python -m scripts.evaluate
python -m scripts.make_figures
```

## Next steps

- Fine-tune the network (CNN, then a Vision Transformer) to reduce false alarms at the same recall.
- Track experiments and models with MLflow instead of storing the model in Git.
- Monitor the defect rate and input drift in production.
- Defect localization heatmaps (Grad-CAM).
