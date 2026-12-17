from functools import lru_cache
from io import BytesIO

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from PIL import Image

from defect_inspector.predictor import Predictor

app = FastAPI(
    title="Defect Inspector",
    description="Upload a photo of a cast part and get OK or DEFECT.",
    version="0.1.0",
)


@lru_cache
def get_predictor() -> Predictor:
    """Load the models once; every request reuses the same Predictor."""
    return Predictor.from_file()


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    predictor: Predictor = Depends(get_predictor),
) -> dict:
    content = await file.read()
    try:
        image = Image.open(BytesIO(content))
        image.load()
    except OSError:
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid image.")
    return predictor.predict(image)