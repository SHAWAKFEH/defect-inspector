"""Production monitoring: remember recent predictions and summarize them.

Why: once a model is live, nobody labels the new photos, so accuracy can't be
measured directly. What we *can* watch is the model's behaviour. If the reject
rate or the typical defect probability suddenly shifts, the camera, lighting or
parts have probably changed (data drift) and the model needs checking.

Each prediction is also printed as one JSON line, so it shows up in the hosting
platform's log viewer and can be shipped to a log store later.
"""

import json
import statistics
import time
from collections import deque
from dataclasses import asdict, dataclass
from threading import Lock


@dataclass
class PredictionRecord:
    timestamp: float
    label: str
    defect_probability: float
    latency_ms: float
    brightness: float  # mean pixel value 0-255 of the uploaded photo


class PredictionMonitor:
    """Thread-safe rolling window of the most recent predictions."""

    def __init__(self, window: int = 1000, log: bool = True) -> None:
        self._records: deque[PredictionRecord] = deque(maxlen=window)
        self._lock = Lock()
        self._log = log
        self.started = time.time()

    def record(self, record: PredictionRecord) -> None:
        with self._lock:
            self._records.append(record)
        if self._log:
            print(json.dumps({"event": "prediction", **asdict(record)}), flush=True)

    def summary(self) -> dict:
        with self._lock:
            records = list(self._records)
        if not records:
            return {"predictions": 0, "uptime_minutes": round((time.time() - self.started) / 60, 1)}

        probs = [r.defect_probability for r in records]
        latencies = sorted(r.latency_ms for r in records)
        rejects = sum(r.label == "DEFECT" for r in records)
        reviews = sum(r.label == "REVIEW" for r in records)
        return {
            "predictions": len(records),
            "rejected": rejects,
            "reject_rate": round(rejects / len(records), 3),
            "sent_to_review": reviews,
            "review_rate": round(reviews / len(records), 3),
            "mean_defect_probability": round(statistics.fmean(probs), 3),
            "latency_ms_p50": round(latencies[len(latencies) // 2], 1),
            "latency_ms_p95": round(latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))], 1),
            "mean_brightness": round(statistics.fmean(r.brightness for r in records), 1),
            "uptime_minutes": round((time.time() - self.started) / 60, 1),
            "last": [asdict(r) for r in records[-10:]][::-1],
        }
