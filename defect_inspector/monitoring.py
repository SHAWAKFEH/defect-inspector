"""Production monitoring: remember recent predictions and summarize them.

Why: once a model is live, nobody labels the new photos, so accuracy can't be
measured directly. What we *can* watch is the model's behaviour. If the reject
rate or the typical defect probability suddenly shifts, the camera, lighting or
parts have probably changed (data drift) and the model needs checking.

Each prediction is also printed as one JSON line, so it shows up in the hosting
platform's log viewer and can be shipped to a log store later.

Drift alerts compare the recent window with reference values measured on the
training photos (stored in the model card). When an alert starts, one
"drift_alert" JSON line is logged, so a log-based alert rule can pick it up.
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


MIN_SAMPLES = 20          # don't judge drift from a handful of photos
MAX_REVIEW_RATE = 0.10    # validation sent ~2% to review; 10% means something changed


def drift_alerts(records: list[PredictionRecord], reference: dict | None) -> list[str]:
    """Human-readable alerts; empty when behaviour matches the training data."""
    if not reference or len(records) < MIN_SAMPLES:
        return []
    alerts = []
    brightness = statistics.fmean(r.brightness for r in records)
    if abs(brightness - reference["brightness_mean"]) > reference["brightness_std"]:
        alerts.append(
            f"Input brightness shifted: recent mean {brightness:.1f} vs training "
            f"{reference['brightness_mean']:.1f} (check lighting or camera)"
        )
    review_rate = sum(r.label == "REVIEW" for r in records) / len(records)
    if review_rate > MAX_REVIEW_RATE:
        alerts.append(
            f"{review_rate:.0%} of recent parts were borderline (expected about "
            f"{reference.get('review_rate', 0.02):.0%}): the model is unsure about the new photos"
        )
    return alerts


class PredictionMonitor:
    """Thread-safe rolling window of the most recent predictions."""

    def __init__(self, window: int = 1000, log: bool = True, reference: dict | None = None) -> None:
        self._records: deque[PredictionRecord] = deque(maxlen=window)
        self._lock = Lock()
        self._log = log
        self._alerting = False
        self.reference = reference
        self.started = time.time()

    def record(self, record: PredictionRecord) -> None:
        with self._lock:
            self._records.append(record)
            alerts = drift_alerts(list(self._records), self.reference)
            started_alerting = bool(alerts) and not self._alerting
            self._alerting = bool(alerts)
        if self._log:
            print(json.dumps({"event": "prediction", **asdict(record)}), flush=True)
            if started_alerting:
                print(json.dumps({"event": "drift_alert", "alerts": alerts}), flush=True)

    def summary(self) -> dict:
        with self._lock:
            records = list(self._records)
        if not records:
            return {
                "status": "warming_up",
                "predictions": 0,
                "uptime_minutes": round((time.time() - self.started) / 60, 1),
            }
        alerts = drift_alerts(records, self.reference)
        status = "alert" if alerts else ("ok" if len(records) >= MIN_SAMPLES else "warming_up")

        probs = [r.defect_probability for r in records]
        latencies = sorted(r.latency_ms for r in records)
        rejects = sum(r.label == "DEFECT" for r in records)
        reviews = sum(r.label == "REVIEW" for r in records)
        return {
            "status": status,
            "alerts": alerts,
            "predictions": len(records),
            "rejected": rejects,
            "reject_rate": round(rejects / len(records), 3),
            "sent_to_review": reviews,
            "review_rate": round(reviews / len(records), 3),
            "mean_defect_probability": round(statistics.fmean(probs), 3),
            "latency_ms_p50": round(latencies[len(latencies) // 2], 1),
            "latency_ms_p95": round(latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))], 1),
            "mean_brightness": round(statistics.fmean(r.brightness for r in records), 1),
            "reference": self.reference,
            "uptime_minutes": round((time.time() - self.started) / 60, 1),
            "last": [asdict(r) for r in records[-10:]][::-1],
        }
