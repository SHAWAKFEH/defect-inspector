import json
import time
from functools import lru_cache
from io import BytesIO
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageStat

from defect_inspector.monitoring import PredictionMonitor, PredictionRecord
from defect_inspector.predictor import CNNPredictor

app = FastAPI(
    title="Defect Inspector",
    description=(
        "Upload a photo of a cast part and get OK or DEFECT, with an optional "
        "Grad-CAM heatmap showing where the model sees the defect."
    ),
    version="0.2.0",
)

STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home() -> str:
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


@lru_cache
def get_predictor() -> CNNPredictor:
    """Load the model once; every request reuses the same predictor."""
    return CNNPredictor.from_file()


@lru_cache
def get_monitor() -> PredictionMonitor:
    """Drift reference values (training-photo statistics) come from the model card."""
    card = Path("models/model_card.json")
    reference = json.loads(card.read_text()).get("reference") if card.exists() else None
    return PredictionMonitor(reference=reference)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    explain: bool = Query(False, description="Also return a Grad-CAM heatmap (PNG, base64)"),
    predictor: CNNPredictor = Depends(get_predictor),
    monitor: PredictionMonitor = Depends(get_monitor),
) -> dict:
    content = await file.read()
    try:
        image = Image.open(BytesIO(content))
        image.load()
    except OSError:
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid image.")

    start = time.perf_counter()
    result = predictor.predict(image, explain=explain)
    latency_ms = (time.perf_counter() - start) * 1000

    monitor.record(
        PredictionRecord(
            timestamp=time.time(),
            label=result["label"],
            defect_probability=result["defect_probability"],
            latency_ms=round(latency_ms, 1),
            brightness=round(ImageStat.Stat(image.convert("L")).mean[0], 1),
        )
    )
    return result


@app.get("/stats")
def stats(monitor: PredictionMonitor = Depends(get_monitor)) -> dict:
    """Live behaviour of the model (rolling window) and drift alerts against the training data."""
    return monitor.summary()
