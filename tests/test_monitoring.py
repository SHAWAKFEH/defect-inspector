import time

from defect_inspector.monitoring import PredictionMonitor, PredictionRecord


def record(label: str, prob: float, latency: float = 10.0, brightness: float = 140.0) -> PredictionRecord:
    return PredictionRecord(time.time(), label, prob, latency, brightness=brightness)


def test_empty_monitor_reports_zero_predictions():
    assert PredictionMonitor(log=False).summary()["predictions"] == 0


def test_summary_counts_rejects_and_rate():
    monitor = PredictionMonitor(log=False)
    for label, prob in [("DEFECT", 0.9), ("OK", 0.01), ("OK", 0.02), ("DEFECT", 0.8)]:
        monitor.record(record(label, prob))
    summary = monitor.summary()
    assert summary["predictions"] == 4
    assert summary["rejected"] == 2
    assert summary["reject_rate"] == 0.5
    assert summary["last"][0]["defect_probability"] == 0.8  # newest first


def test_window_keeps_only_recent_predictions():
    monitor = PredictionMonitor(window=3, log=False)
    for _ in range(5):
        monitor.record(record("OK", 0.1))
    assert monitor.summary()["predictions"] == 3


def test_reviews_are_counted_separately():
    monitor = PredictionMonitor(log=False)
    for label in ["REVIEW", "OK", "OK", "DEFECT"]:
        monitor.record(record(label, 0.5))
    summary = monitor.summary()
    assert summary["sent_to_review"] == 1
    assert summary["review_rate"] == 0.25
    assert summary["rejected"] == 1


REFERENCE = {"brightness_mean": 142.7, "brightness_std": 10.2, "review_rate": 0.015}


def test_no_alert_while_warming_up():
    monitor = PredictionMonitor(log=False, reference=REFERENCE)
    for _ in range(5):
        monitor.record(record("OK", 0.01, brightness=60.0))
    summary = monitor.summary()
    assert summary["status"] == "warming_up"
    assert summary["alerts"] == []


def test_normal_photos_are_ok():
    monitor = PredictionMonitor(log=False, reference=REFERENCE)
    for _ in range(30):
        monitor.record(record("OK", 0.01, brightness=145.0))
    assert monitor.summary()["status"] == "ok"


def test_darker_photos_raise_a_brightness_alert():
    monitor = PredictionMonitor(log=False, reference=REFERENCE)
    for _ in range(30):
        monitor.record(record("OK", 0.01, brightness=100.0))
    summary = monitor.summary()
    assert summary["status"] == "alert"
    assert "brightness" in summary["alerts"][0]


def test_many_borderline_parts_raise_an_alert():
    monitor = PredictionMonitor(log=False, reference=REFERENCE)
    for i in range(30):
        monitor.record(record("REVIEW" if i % 3 == 0 else "OK", 0.4))
    assert any("borderline" in alert for alert in monitor.summary()["alerts"])


def test_alert_is_logged_once_when_it_starts(capsys):
    monitor = PredictionMonitor(log=True, reference=REFERENCE)
    for _ in range(25):
        monitor.record(record("OK", 0.01, brightness=90.0))
    assert capsys.readouterr().out.count("drift_alert") == 1

