# Defect Inspector

![CI](https://github.com/SHAWAKFEH/defect-inspector/actions/workflows/ci.yml/badge.svg)

**🚀 Live demo: [defect-inspector.onrender.com](https://defect-inspector.onrender.com)** (free hosting: the first visit after a quiet period takes about a minute to wake up)

A visual quality inspection service: drop in a photo of a cast metal part, get **Pass**, **Review** or **Reject**,
plus a **heatmap of where the model sees the defect**.
Built end to end like a production ML service: a leakage-free data split, a baseline and a fine-tuned CNN
tracked and registered with **MLflow**, a safety-first threshold with a human **review band**, **Grad-CAM** explanations, live **monitoring**,
a web interface and API, Docker, CI on every push, and a public deployment.

<p>
  <img src="docs/images/web-ui-pass.png" alt="Web interface showing a Pass verdict" width="49%">
  <img src="docs/images/web-ui-reject.png" alt="Web interface showing a Reject verdict" width="49%">
</p>

## Results (held-out test set, 195 images: 117 defective, 78 good)

| Model | Defects caught | False alarms | Precision | Accuracy |
|---|---|---|---|---|
| v1: frozen ResNet-18 features + logistic regression | 117 / 117 | 11 / 78 | 0.914 | 0.944 |
| v1b: ResNet-18, only the last layer trained | 117 / 117 | 71 / 78 | 0.622 | 0.636 |
| **v2: ResNet-18 fine-tuned end to end (served)** | **117 / 117** | **0 / 78** | **1.000** | **1.000** |
| v2-ViT: DeiT-Tiny Vision Transformer fine-tuned (comparison) | 115 / 117 | 0 / 78 | 1.000 | 0.990 |

Majority-class baseline accuracy: 0.60.

The Vision Transformer (DeiT-Tiny, 5.7M parameters, similar compute to ResNet-18) separates the classes almost as well
(test AUC 1.000), but at a threshold set the same way (≥ 99% of validation defects) it missed 2 defective parts while the
ResNet missed none, so the CNN stays in production. With only 910 training photos this is the expected result:
transformers have weaker built-in assumptions about images than CNNs and usually need more data to pull ahead.

In quality inspection, a missed defect reaches a customer, while a false alarm only costs a second look.
So each model's threshold is chosen on the **validation set** (v2: the highest threshold that still catches
every validation defect), the model is selected on validation, and the test set is only scored for the record.

**What the numbers do and don't say.** With 0 misses in 117 defects and 0 false alarms in 78 good parts,
the true rates are below about 2.6% and 3.8% respectively (95% confidence, rule of three). The test set is small,
the photos are clean and uniform, and about 60% are defective (far above a real line), so production precision
would be lower and new lighting or part types would need re-validation. The test set was also used to report v1
before v2 existed; v2 was chosen on validation scores, not on the test set.

### Pass, Review or Reject

A single threshold forces every part into Pass or Reject, even when the model is unsure. v2 has a **review band**:

| Defect probability | Verdict | Meaning |
|---|---|---|
| ≥ 0.77 (threshold) | **Reject** | caught every validation defect |
| 0.20 to 0.77 | **Review** | borderline: a person checks the part |
| < 0.20 | **Pass** | |

On validation 4 parts (all good) and on test 2 parts (all good) land in Review, about 2–3% of parts, while no
defect falls below the band. On a real line this is where unusual parts and drift show up first.

<img src="docs/images/confusion_matrix_cnn.png" alt="Confusion matrix of the fine-tuned CNN on the test set" width="420">

## Where the model looks (Grad-CAM)

![Grad-CAM heatmaps on defective test-set parts](docs/images/gradcam.png)

Grad-CAM weights the last convolutional feature maps by how much each one pushes the DEFECT score, giving a
coarse (7×7, upscaled) map of the regions behind a decision. The web page shows it as an amber overlay and the API
returns it with `?explain=true`. It shows where the evidence is, not a precise defect outline.

## How it works

```mermaid
flowchart LR
    A[Part photo] --> B[Resize 224x224<br/>normalize]
    B --> C[ResNet-18<br/>fine-tuned]
    C --> D{P DEFECT<br/>at least threshold?}
    D -- yes --> E[Reject + heatmap]
    D -- no --> R{at least 0.20?}
    R -- yes --> V[Review by a person]
    R -- no --> F[Pass]
    C -.-> G[Grad-CAM]
    G -.-> E
    E --> H[Monitor: /stats]
    V --> H
    F --> H
```

- **Training** (`scripts/finetune.py`): ImageNet ResNet-18 with a 1-output head, trained end to end (AdamW, cosine LR,
  8 epochs) with rotation, flip and brightness augmentation, which suit top-down photos of round parts.
- **Experiment tracking**: every run logs its parameters, per-epoch losses and validation/test scores to **MLflow**.
  The baseline is logged the same way (`scripts/log_baseline.py`), so all models sit side by side in `mlflow ui`.
- **Promotion and registry** (`scripts/promote.py`): picks the serving threshold on validation, registers the model in
  the **MLflow Model Registry** as a new version and moves the `production` alias to it (rollback = move the alias back),
  and writes `models/model_card.json`: version, threshold, review band, metrics, registry version and the weights' SHA-256.
- **Model artifacts outside Git**: the weights are published as a **GitHub Release** asset (`model-cnn-…`).
  The Docker build downloads them with `ADD --checksum`, so the image can only contain exactly the promoted model,
  and `python -m scripts.fetch_model` does the same for local development.
- **Serving**: the API loads the model card, so the threshold always travels with the weights it was tuned for.
  Training and serving share the same preprocessing code (`defect_inspector/cnn.py`), which avoids training-serving skew.
- **Monitoring**: every prediction is logged as one JSON line, and `GET /stats` summarizes the recent window
  (reject rate, review rate, mean defect probability, latency p50/p95, input brightness). Unlabelled production data
  can't give accuracy, so `/stats` also runs **drift checks** against reference values measured on the training photos
  (stored in the model card): average brightness more than one standard deviation from training (lighting or camera
  changed), or more than 10% of parts landing in Review (the model is unsure about the new photos). It reports
  `status: ok | warming_up | alert` with readable reasons, and logs one `drift_alert` line when an alert starts.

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
defect_inspector/   package: data, cnn, explain (Grad-CAM), monitoring, metrics, predictor, API, web page
scripts/            finetune, promote, fetch_model, log_baseline, make_cnn_figures (v2); make_splits … evaluate (v1)
tests/              56 pytest tests (no dataset or download needed: fakes, random weights, temp files)
models/             model_card.json (served model: version, threshold, checksum, release URL), inspector.joblib (v1)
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
# {"label": "DEFECT", "defect_probability": 0.9993, "threshold": 0.7725, "review_from": 0.2, "model_version": "cnn-baebf3df"}

curl -F "file=@path/to/part.jpeg" "http://127.0.0.1:8000/predict?explain=true"   # adds "heatmap_png" (base64)
curl http://127.0.0.1:8000/stats                                                  # live monitoring summary
```

## Develop locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
python -m scripts.fetch_model        # production weights from the GitHub Release, checksum verified
pytest
uvicorn defect_inspector.api:app --reload
```

Retrain (after downloading the dataset into `data/raw/` and the ImageNet ResNet-18 weights into `models/resnet18-imagenet.pth`):

```bash
pip install -r requirements-train.txt
python -m scripts.finetune --epochs 8 --lr 3e-4          # one MLflow run per call
python -m scripts.finetune --epochs 8 --lr 1e-3 --freeze-backbone
python -m scripts.log_baseline                           # v1, scored the same way
mlflow ui                                                # compare runs at http://127.0.0.1:5000
python -m scripts.finetune --arch deit_tiny --epochs 8 --lr 1e-4   # Vision Transformer comparison
python -m scripts.promote cnn-<run id> --min-recall 1.0 --review-from 0.2   # registry + model_card.json
gh release create model-cnn-<run id> models/defect_cnn.pt                    # publish the weights
python -m scripts.make_cnn_figures
```

The v1 pipeline (`make_splits`, `extract_features`, `train`, `evaluate`, `make_figures`) is kept for comparison.

## Limitations

- All photos come from one dataset: one part type, one camera setup, even lighting. The model has not been tested on
  other cameras, lines or part designs, and would need new labelled photos and re-validation before real use.
  The drift checks are there to flag exactly that situation.
- The review band (0.20 to 0.77) was set from validation data. On a real line it should be tuned with the inspectors
  who do the checks, trading review workload against risk.
- The defect share (about 60%) is far above a real line, so real-world precision would be lower than measured here.
