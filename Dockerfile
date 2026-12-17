FROM python:3.14-slim

ENV PYTHONUNBUFFERED=1 \
    TORCH_HOME=/opt/torch

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN python -c "from torchvision import models; models.resnet18(weights=models.ResNet18_Weights.DEFAULT)"

COPY defect_inspector/ defect_inspector/
COPY models/inspector.joblib models/inspector.joblib

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

CMD ["uvicorn", "defect_inspector.api:app", "--host", "0.0.0.0", "--port", "8000"]