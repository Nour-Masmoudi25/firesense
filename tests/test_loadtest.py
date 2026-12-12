"""Tests hors ligne du test de charge (aucun appel AWS).

Lancer :  python -m unittest tests.test_loadtest -v
"""
import csv
import io
import json
import unittest
from datetime import datetime, timezone

from ml.feature_names import FEATURES, FIRE_FEATURES
from scripts import endpoint_loadtest as lt

COLUMNS = ["date", "zone_id"] + FEATURES + FIRE_FEATURES


def fake_csv(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    for day, zone, value in rows:
        writer.writerow({"date": day, "zone_id": zone, **{name: value for name in FEATURES + FIRE_FEATURES}})
    return io.StringIO(out.getvalue())


class DataTests(unittest.TestCase):
    def test_day_range(self):
        self.assertEqual(lt.day_range("2024-08-30", 4), ["2024-08-30", "2024-08-31", "2024-09-01", "2024-09-02"])

    def test_load_days_keeps_only_requested_days_and_features(self):
        by_day = lt.load_days(fake_csv([("2024-08-01", "Z1", 1), ("2024-08-01", "Z2", 2), ("2024-08-02", "Z1", 3),
                                        ("2024-09-09", "Z1", 4)]), ["2024-08-01", "2024-08-02", "2024-08-03"])
        self.assertEqual([len(by_day[d]) for d in sorted(by_day)], [2, 1, 0])
        self.assertEqual(set(by_day["2024-08-01"][0]), set(FEATURES + FIRE_FEATURES))   # aucune étiquette

    def test_load_days_drops_non_finite_rows(self):
        by_day = lt.load_days(fake_csv([("2024-08-01", "Z1", "nan"), ("2024-08-01", "Z2", 2)]), ["2024-08-01"])
        self.assertEqual(len(by_day["2024-08-01"]), 1)

    def test_bodies_are_valid_endpoint_payloads(self):
        by_day = {"d1": [{"a": 1}, {"a": 2}], "d2": [], "d3": [{"a": 3}]}
        full, single = lt.full_day_bodies(by_day), lt.single_zone_bodies(by_day)
        self.assertEqual([len(json.loads(b)["records"]) for b in full], [2, 1])
        self.assertEqual([len(json.loads(b)["records"]) for b in single], [1, 1])


class MeasureTests(unittest.TestCase):
    def test_percentile(self):
        values = list(range(1, 101))
        self.assertEqual((lt.percentile(values, 50), lt.percentile(values, 95), lt.percentile(values, 99)), (50, 95, 99))
        self.assertIsNone(lt.percentile([], 50))

    def test_measure_counts_every_request_and_cycles_through_bodies(self):
        seen = []
        result = lt.measure(lambda body: seen.append(body) or 200, [b"a", b"b", b"c"], 7, 3)
        self.assertEqual(len(result["results"]), 7)
        self.assertEqual(sorted(seen), sorted([b"a", b"b", b"c", b"a", b"b", b"c", b"a"]))

    def test_errors_are_counted_not_raised(self):
        def call(body):
            if body == b"bad":
                raise ValueError("x")
            return 5
        summary = lt.summarize(lt.measure(call, [b"ok", b"bad"], 10, 2))
        self.assertEqual(summary["errors"], 5)
        self.assertEqual(summary["statuses"], {"5": 5, "ValueError": 5})

    def test_request_count_is_capped(self):
        self.assertEqual(lt.measure(lambda b: 1, [b""], 10**6, 8)["requests"], lt.MAX_REQUESTS)

    def test_summary_throughput_uses_records_per_request(self):
        measurement = {"requests": 10, "workers": 2, "seconds": 2.0, "results": [(10.0, 3, None)] * 10}
        summary = lt.summarize(measurement, records_per_request=258)
        self.assertEqual(summary["requests_per_second"], 5.0)
        self.assertEqual(summary["records_per_second"], 1290.0)
        self.assertEqual(summary["latency_ms"]["p50"], 10.0)

    def test_status_codes_are_summarised_for_the_api(self):
        results = [(5.0, 200, None)] * 3 + [(2.0, 429, None)] * 7
        summary = lt.summarize({"requests": 10, "workers": 8, "seconds": 1.0, "results": results})
        self.assertEqual(summary["statuses"], {"200": 3, "429": 7})
        self.assertEqual(summary["errors"], 0)


class FakeCloudWatch:
    def __init__(self):
        self.calls = []

    def get_metric_statistics(self, **kwargs):
        self.calls.append(kwargs)
        metric = kwargs["MetricName"]
        if "ExtendedStatistics" in kwargs:
            return {"Datapoints": [{"ExtendedStatistics": {"p50": 8000.0, "p95": 20000.0}}]}
        if metric in lt.CLOUDWATCH_METRICS:
            return {"Datapoints": [{"Sum": 100.0}, {"Sum": 50.0}]}
        return {"Datapoints": [{"Average": 10000.0, "Maximum": 40000.0}, {"Average": 12000.0, "Maximum": 30000.0}]}


class CloudWatchTests(unittest.TestCase):
    def test_summary_converts_microseconds_to_milliseconds(self):
        cw = FakeCloudWatch()
        now = datetime.now(timezone.utc)
        out = lt.cloudwatch_summary(cw, "firesense-loadtest-x", now, now)
        self.assertEqual(out["Invocations"], 150.0)
        self.assertEqual(out["ModelLatency_ms"], {"average": 11.0, "max": 40.0})
        self.assertEqual(out["ModelLatency_percentiles_ms"], {"p50": 8.0, "p95": 20.0})

    def test_statistics_and_extended_statistics_are_never_mixed(self):
        cw = FakeCloudWatch()
        now = datetime.now(timezone.utc)
        lt.cloudwatch_summary(cw, "e", now, now)
        for call in cw.calls:
            self.assertFalse("Statistics" in call and "ExtendedStatistics" in call)
            self.assertEqual(call["Dimensions"][1], {"Name": "VariantName", "Value": "AllTraffic"})


if __name__ == "__main__":
    unittest.main()
