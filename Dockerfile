FROM python:3.14-slim

ENV PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY defect_inspector/ defect_inspector/
COPY models/defect_cnn.pt models/model_card.json models/

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

CMD ["uvicorn", "defect_inspector.api:app", "--host", "0.0.0.0", "--port", "8000"]