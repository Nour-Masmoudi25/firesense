"""Tests hors ligne du rejeu de données réelles (aucun appel AWS).

Lancer :  python -m unittest tests.test_kinesis_replay -v
"""
import csv
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace

from etl.kinesis_to_s3 import transform_day, write_day
from scripts import kinesis_replay_real as replay
from scripts.kinesis_demo import build_grid

FIRE_COLS = ["latitude", "longitude", "acq_date", "acq_time", "confidence", "type"]
WEATHER_COLS = ["zone_id", "date", "tmax", "precip"]


class FakeS3:
    """Imite juste ce qu'on utilise de S3, en mémoire."""

    def __init__(self):
        self.objects = {}

    def put_object(self, Bucket, Key, Body, **_):
        self.objects[Key] = Body

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self.objects[Key])}

    def list_objects_v2(self, Bucket, Prefix, **_):
        return {"Contents": [{"Key": k} for k in self.objects if k.startswith(Prefix)]}


def write(path, columns, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.grid = build_grid()
        zone = self.grid["zones"][0]
        i, j = int(zone[1:4]), int(zone[5:8])
        lat = self.grid["south"] + (i + 0.5) * self.grid["step"]
        lon = self.grid["west"] + (j + 0.5) * self.grid["step"]
        self.zone = zone
        firms = self.tmp / "firms"
        firms.mkdir()
        # fichier de 5 jours : un feu conservé, un feu de faible confiance (écarté), un hors période
        write(firms / "2024-08-01.csv", FIRE_COLS, [
            dict(latitude=lat, longitude=lon, acq_date="2024-08-02", acq_time="1200", confidence="n", type="0"),
            dict(latitude=lat, longitude=lon, acq_date="2024-08-02", acq_time="1300", confidence="l", type="0"),
            dict(latitude=lat, longitude=lon, acq_date="2024-07-31", acq_time="1300", confidence="h", type="0"),
        ])
        (firms / "2024-08-06.csv").write_text("not a csv at all", encoding="utf-8")  # fichier invalide
        write(firms / "2024-07-27.csv", FIRE_COLS, [])                                # en-têtes seuls
        write(firms / "2023-01-01.csv", FIRE_COLS, [])                                # hors fenêtre
        self.firms = firms
        self.weather = self.tmp / "weather.csv"
        write(self.weather, WEATHER_COLS, [
            dict(zone_id=zone, date="2024-08-01", tmax="33.1", precip="0.0"),
            dict(zone_id=zone, date="2024-08-02", tmax="", precip="1.5"),
            dict(zone_id=zone, date="2024-09-01", tmax="30", precip="0"),
        ])

    def args(self, **extra):
        base = dict(start="2024-08-01", end="2024-08-03", firms_dir=self.firms, weather=self.weather)
        return SimpleNamespace(**{**base, **extra})

    def test_days_between_includes_both_ends(self):
        self.assertEqual(list(replay.days_between("2024-08-30", "2024-09-02")),
                         ["2024-08-30", "2024-08-31", "2024-09-01", "2024-09-02"])

    def test_read_fires_filters_period_and_skips_invalid_file(self):
        columns, rows = replay.read_fires(self.firms, "2024-08-01", "2024-08-03")
        self.assertEqual(columns, FIRE_COLS)
        self.assertEqual([r["acq_date"] for r in rows], ["2024-08-02", "2024-08-02"])

    def test_read_weather_filters_period(self):
        columns, rows = replay.read_weather(self.weather, "2024-08-01", "2024-08-03")
        self.assertEqual(columns, WEATHER_COLS)
        self.assertEqual(len(rows), 2)

    def test_pack_then_read_slice(self):
        out = self.tmp / "slice.zip"
        replay.pack_slice(out, self.args())
        with zipfile.ZipFile(out) as archive:
            self.assertEqual(sorted(archive.namelist()), ["real/fires.csv", "real/weather.csv"])
            archive.extractall(self.tmp)
        data = replay.read_slice(self.tmp / "real")
        self.assertEqual((len(data["fires"]), len(data["weather"])), (2, 2))

    def test_read_slice_zip_gives_same_rows_as_unzipped_files(self):
        out = self.tmp / "slice.zip"
        replay.pack_slice(out, self.args())
        data = replay.read_slice_zip(out)
        self.assertEqual((len(data["fires"]), len(data["weather"])), (2, 2))
        self.assertEqual(data["fires"][0]["acq_date"], "2024-08-02")

    def test_daily_fire_stats_lists_fires_only_in_day_order(self):
        _, expected, _ = self.run_lambda_locally()
        self.assertEqual(replay.daily_fire_stats(expected), [
            {"date": "2024-08-01", "brutes": 0, "conservees": 0},
            {"date": "2024-08-02", "brutes": 2, "conservees": 1},
            {"date": "2024-08-03", "brutes": 0, "conservees": 0}])

    @unittest.skipUnless((Path(__file__).resolve().parents[1] / "share/kinesis_real_2024-08.zip").exists(),
                         "tranche réelle absente de share/")
    def test_real_slice_matches_the_totals_verified_on_aws(self):
        """Le calcul local de la tranche réelle doit redonner 9 094 lignes brutes -> 8 454 conservées."""
        data = replay.read_slice_zip(Path(__file__).resolve().parents[1] / "share/kinesis_real_2024-08.zip")
        expected = replay.expected_counts(replay.build_payloads(data, "2024-08-01", "2024-08-31"), self.grid)
        self.assertEqual(len(expected), 62)
        self.assertEqual((sum(r for r, _ in expected.values()), sum(k for _, k in expected.values())), (9094, 8454))

    def test_payloads_one_per_day_and_kind_even_when_empty(self):
        data = {"fires": [], "weather": []}
        payloads = replay.build_payloads(data, "2024-08-01", "2024-08-03")
        self.assertEqual(len(payloads), 6)
        self.assertEqual({(p["kind"], p["date"]) for p in payloads},
                         {(k, d) for k in ("fires", "weather") for d in ("2024-08-01", "2024-08-02", "2024-08-03")})

    def test_payload_too_big_is_refused(self):
        rows = [dict(latitude="35", longitude="9", acq_date="2024-08-01", acq_time="1200",
                     confidence="n", type="0", pad="x" * 1000)] * 1000
        with self.assertRaises(SystemExit):
            replay.build_payloads({"fires": rows, "weather": []}, "2024-08-01", "2024-08-01")

    def run_lambda_locally(self):
        """Joue le travail de la Lambda dans un faux S3, puis renvoie (s3, expected, payloads)."""
        _, fires = replay.read_fires(self.firms, "2024-08-01", "2024-08-03")
        _, weather = replay.read_weather(self.weather, "2024-08-01", "2024-08-03")
        payloads = replay.build_payloads({"fires": fires, "weather": weather}, "2024-08-01", "2024-08-03")
        s3 = FakeS3()
        for payload in payloads:
            # la Lambda reçoit le lot après un aller-retour JSON, comme avec Kinesis
            write_day(s3, "bucket", "pref", json.loads(json.dumps(payload)), self.grid)
        return s3, replay.expected_counts(payloads, self.grid), payloads

    def test_expected_counts_use_lambda_cleaning(self):
        _, expected, _ = self.run_lambda_locally()
        self.assertEqual(expected["fires", "2024-08-02"], (2, 1))   # faible confiance écartée
        self.assertEqual(expected["fires", "2024-08-01"], (0, 0))
        self.assertEqual(expected["weather", "2024-08-02"], (1, 1))

    def test_verify_outputs_passes_when_s3_matches(self):
        s3, expected, _ = self.run_lambda_locally()
        replay.verify_outputs(s3, "bucket", "pref", expected, seconds=1)

    def test_verify_outputs_detects_a_difference(self):
        s3, expected, _ = self.run_lambda_locally()
        key = "pref/clean/fires/date=2024-08-02/fires.csv"
        s3.objects[key] = s3.objects[key].split(b"\n")[0] + b"\n"   # on vide les lignes
        with self.assertRaises(ValueError):
            replay.verify_outputs(s3, "bucket", "pref", expected, seconds=1)

    def test_transform_day_rejects_row_outside_day(self):
        bad = {"kind": "weather", "date": "2024-08-01",
               "rows": [dict(zone_id="Z", date="2024-08-02", tmax="1", precip="0")]}
        with self.assertRaises(ValueError):
            transform_day(bad, self.grid)


if __name__ == "__main__":
    unittest.main()
