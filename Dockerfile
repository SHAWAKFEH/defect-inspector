# syntax=docker/dockerfile:1
FROM python:3.14-slim

# One thread: on small shared CPUs, extra threads only fight each other.
ENV PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY defect_inspector/ defect_inspector/
COPY models/model_card.json models/

# The model weights are a versioned release artifact, not part of the Git repo.
# --checksum makes the build fail if the downloaded file is not exactly the promoted model.
ADD --chmod=644 --checksum=sha256:81da01813b206310183c1aabd06eb896f8d108026c89b4b43f92a60ba6b86a8a \
    https://github.com/SHAWAKFEH/defect-inspector/releases/download/model-cnn-baebf3df/defect_cnn.pt models/defect_cnn.pt

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

CMD ["uvicorn", "defect_inspector.api:app", "--host", "0.0.0.0", "--port", "8000"]
