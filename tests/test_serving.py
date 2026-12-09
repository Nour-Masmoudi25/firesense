"""Tests de l'API sans serveur (serve/handler.py), de l'export (ml/export_serving.py) et de infra/firesense-api.yaml.

SANS AWS : le stockage S3 est remplacé par un dossier local. Test central : le calcul de la Lambda
(sans scikit-learn) doit donner EXACTEMENT les mêmes risques que le modèle scikit-learn.

Lancer :  python -m unittest tests.test_serving -v
"""
import gzip
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "tests"))
import export_serving as ex  # noqa: E402
from serve import handler as h  # noqa: E402


def find(*cands):
    for c in cands:
        if (ROOT / c).exists():
            return ROOT / c
    return None


DATASET = find("data/dataset.csv", "share/dataset.csv.gz")
MODEL = find("models/risk_model.joblib")
TOKEN = "jeton-de-test-0123456789"


class NoSuchKey(Exception):
    pass


@unittest.skipUnless(DATASET and MODEL, "dataset ou modèle introuvable")
class ServingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out = Path(cls.tmp.name)
        cls.bundle = joblib.load(MODEL)
        cls.df = pd.read_csv(DATASET, parse_dates=["date"])
        cls.model = ex.export_model(cls.bundle, cls.out)
        (cls.out / "levels.json").write_text(json.dumps(ex.level_rates(cls.df, cls.bundle)), encoding="utf-8")
        cls.dates = ex.export_days(cls.df, list(cls.bundle["features"]), cls.out)
        (cls.out / "index.json").write_text(json.dumps({"first": min(cls.dates), "last": max(cls.dates), "dates": cls.dates}))
        cls.day = "2025-08-23"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        h._cache.clear()
        os.environ["API_TOKEN"] = TOKEN

        def fake_read(name):
            p = self.out / name
            if not p.exists():
                raise NoSuchKey("NoSuchKey: The specified key does not exist")
            return p.read_bytes()
        self._orig = h.read_object
        h.read_object = fake_read

    def tearDown(self):
        h.read_object = self._orig

    def call(self, path, params=None, token=TOKEN, method="GET"):
        event = {"rawPath": path, "queryStringParameters": params,
                 "headers": {"x-firesense-token": token} if token is not None else {},
                 "requestContext": {"http": {"method": method}}}
        res = h.lambda_handler(event, None)
        return res["statusCode"], json.loads(res["body"])

    # ----- le calcul
    def test_lambda_math_equals_sklearn(self):
        d = self.df[self.df["date"] == self.day]
        expected = self.bundle["model"].predict_proba(d[self.bundle["features"]])[:, 1]
        rows, error = h.scored_day(self.day)
        self.assertIsNone(error)
        mine = pd.Series({r["zone_id"]: r["risque"] for r in rows}).reindex(d["zone_id"]).to_numpy()
        np.testing.assert_allclose(mine, expected, atol=1e-9)

    def test_levels_equal_make_predictions_rule(self):
        d = self.df[self.df["date"] == self.day]
        risk = self.bundle["model"].predict_proba(d[self.bundle["features"]])[:, 1]
        want = [self.bundle["levels"][i] for i in np.searchsorted(self.bundle["thresholds"], risk, side="right")]
        rows, _ = h.scored_day(self.day)
        got = pd.Series({r["zone_id"]: r["niveau"] for r in rows}).reindex(d["zone_id"]).tolist()
        self.assertEqual(got, want)

    def test_exported_days_contain_no_labels(self):
        text = gzip.decompress((self.out / "days" / f"{self.day}.csv.gz").read_bytes()).decode()
        header = text.splitlines()[0]
        self.assertNotIn("label", header)
        self.assertEqual(len(text.splitlines()) - 1, 258)

    # ----- les routes
    def test_risk_route(self):
        status, body = self.call("/risk", {"date": self.day, "zone": "Z000_000"})
        self.assertEqual(status, 200)
        self.assertEqual(body["jour_cible"], "2025-08-24")
        self.assertEqual(body["zone"], "Z000_000")
        self.assertIn(body["niveau"], self.bundle["levels"])
        self.assertAlmostEqual(body["risque_pct"], 100 * body["risque"], delta=0.06)

    def test_top_route_sorted_and_clamped(self):
        status, body = self.call("/top", {"date": self.day, "n": "5"})
        self.assertEqual(status, 200)
        risks = [z["risque_pct"] for z in body["zones"]]
        self.assertEqual(len(risks), 5)
        self.assertEqual(risks, sorted(risks, reverse=True))
        self.assertEqual(len(self.call("/top", {"date": self.day, "n": "99"})[1]["zones"]), 8)
        self.assertEqual(len(self.call("/top", {"date": self.day, "n": "abc"})[1]["zones"]), 5)

    def test_levels_and_health(self):
        status, body = self.call("/levels")
        self.assertEqual(status, 200)
        self.assertEqual([n["niveau"] for n in body["niveaux"]], self.bundle["levels"])
        status, body = self.call("/health")
        self.assertTrue(body["ok"])
        self.assertEqual(body["nombre_de_jours"], len(self.dates))

    # ----- sécurité et erreurs
    def test_token_required(self):
        self.assertEqual(self.call("/levels", token=None)[0], 401)
        self.assertEqual(self.call("/levels", token="mauvais")[0], 401)

    def test_refuses_everything_without_configured_token(self):
        os.environ["API_TOKEN"] = ""
        self.assertEqual(self.call("/levels", token="")[0], 500)

    def test_bad_inputs(self):
        self.assertEqual(self.call("/risk", {"date": "pas-une-date", "zone": "Z000_000"})[0], 400)
        self.assertEqual(self.call("/risk", {"date": "2025-13-45", "zone": "Z000_000"})[0], 400)
        self.assertEqual(self.call("/risk", {"date": self.day, "zone": "../etc"})[0], 400)
        self.assertEqual(self.call("/risk", {"date": self.day, "zone": "Z999_999"})[0], 404)
        status, body = self.call("/risk", {"date": "2030-01-01", "zone": "Z000_000"})
        self.assertEqual(status, 404)
        self.assertIn("jour non disponible", body["erreur"])
        self.assertEqual(self.call("/inconnue")[0], 404)
        self.assertEqual(self.call("/levels", method="POST")[0], 405)


class ApiTemplateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import yaml

        class Loader(yaml.SafeLoader):
            pass

        def tag(loader, suffix, node):
            value = (loader.construct_scalar(node) if isinstance(node, yaml.ScalarNode)
                     else loader.construct_sequence(node))
            return {suffix: value}
        Loader.add_multi_constructor("!", tag)
        cls.t = yaml.load((ROOT / "infra" / "firesense-api.yaml").read_text(encoding="utf-8"), Loader=Loader)

    def test_resources(self):
        kinds = {n: r["Type"] for n, r in self.t["Resources"].items()}
        self.assertEqual(kinds, {"ApiFunction": "AWS::Lambda::Function", "HttpApi": "AWS::ApiGatewayV2::Api",
                                 "Integration": "AWS::ApiGatewayV2::Integration", "DefaultRoute": "AWS::ApiGatewayV2::Route",
                                 "Stage": "AWS::ApiGatewayV2::Stage", "InvokePermission": "AWS::Lambda::Permission"})

    def test_no_iam_and_token_hidden_and_throttled(self):
        self.assertFalse([r for r in self.t["Resources"].values() if r["Type"].startswith("AWS::IAM::")])
        self.assertTrue(self.t["Parameters"]["ApiToken"]["NoEcho"])
        self.assertGreaterEqual(self.t["Parameters"]["ApiToken"]["MinLength"], 16)
        settings = self.t["Resources"]["Stage"]["Properties"]["DefaultRouteSettings"]
        self.assertLessEqual(settings["ThrottlingRateLimit"], 10)

    def test_handler_path_matches_zip(self):
        """Le zip est fabriqué par `python -m zipfile -c … serve/handler.py`, qui range le fichier À PLAT."""
        import subprocess
        import zipfile
        self.assertEqual(self.t["Resources"]["ApiFunction"]["Properties"]["Handler"], "handler.lambda_handler")
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "api.zip"
            subprocess.run([sys.executable, "-m", "zipfile", "-c", str(target), "serve/handler.py"], cwd=ROOT, check=True)
            self.assertEqual(zipfile.ZipFile(target).namelist(), ["handler.py"])


if __name__ == "__main__":
    unittest.main()
