"""Tests des requêtes SQL (analytics/) et du lanceur (scripts/athena_run.py), SANS AWS.

- Les requêtes tournent sur SQLite avec les VRAIES données (même texte SQL qu'Athena) et leurs résultats
  sont comparés à un calcul indépendant en pandas.
- Le lanceur est testé avec un faux client Athena.

Lancer :  python -m unittest tests.test_athena -v
"""
import sqlite3
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import athena_run as ar  # noqa: E402


def find(*cands):
    for c in cands:
        if (ROOT / c).exists():
            return ROOT / c
    return None


DATASET = find("data/dataset.csv", "share/dataset.csv.gz")
PRED = find("data/predictions.csv", "share/predictions.csv.gz")
QUERIES = {n: q for n, q in ar.parse_blocks((ROOT / "analytics" / "athena_queries.sql").read_text(encoding="utf-8"))}


class ParserTests(unittest.TestCase):
    def test_parse_blocks(self):
        text = "-- titre\n-- name: a\n-- commentaire\nSELECT 1\nFROM t;\n\n-- name: b\nSELECT 2;\n"
        self.assertEqual(ar.parse_blocks(text), [("a", "SELECT 1\nFROM t"), ("b", "SELECT 2")])

    def test_missing_semicolon_is_an_error(self):
        with self.assertRaises(ValueError):
            ar.parse_blocks("-- name: a\nSELECT 1\n")

    def test_files_have_expected_blocks(self):
        setup = [n for n, _ in ar.parse_blocks((ROOT / "analytics" / "athena_setup.sql").read_text(encoding="utf-8"))]
        self.assertEqual(setup, ["base", "table_dataset", "table_predictions"])
        self.assertEqual(list(QUERIES), ["niveaux_test", "concentration_test", "precision_top10_par_jour",
                                         "calibration_par_decile", "saisonnalite", "zones_les_plus_touchees"])

    def test_setup_reads_private_prefixes_of_the_bucket(self):
        text = (ROOT / "analytics" / "athena_setup.sql").read_text(encoding="utf-8")
        self.assertIn("s3://{BUCKET}/lake/dataset/", text)
        self.assertIn("s3://{BUCKET}/lake/predictions/", text)
        self.assertNotIn("DROP", text.upper())          # aucune suppression dans nos scripts


class FakeAthena:
    def __init__(self, states, statement="DML"):
        self.states, self.statement, self.calls = list(states), statement, []

    def start_query_execution(self, **kw):
        self.calls.append(kw)
        return {"QueryExecutionId": "q1"}

    def get_query_execution(self, QueryExecutionId):
        state = self.states.pop(0) if len(self.states) > 1 else self.states[0]
        status = {"State": state}
        if state == "FAILED":
            status["StateChangeReason"] = "TABLE_NOT_FOUND"
        return {"QueryExecution": {"Status": status, "StatementType": self.statement,
                                   "Statistics": {"DataScannedInBytes": 5_000_000}}}

    def get_query_results(self, **kw):
        return {"ResultSet": {"Rows": [{"Data": [{"VarCharValue": "x"}]}, {"Data": [{"VarCharValue": "1"}]}]}}


class RunnerTests(unittest.TestCase):
    def test_success_returns_rows_and_scanned_bytes(self):
        fake = FakeAthena(["RUNNING", "SUCCEEDED"])
        rows, scanned = ar.run_query(fake, "SELECT 1", "s3://b/out/", "primary")
        self.assertEqual(rows, [["x"], ["1"]])
        self.assertEqual(scanned, 5_000_000)
        self.assertEqual(fake.calls[0]["WorkGroup"], "primary")
        self.assertEqual(fake.calls[0]["ResultConfiguration"]["OutputLocation"], "s3://b/out/")

    def test_ddl_has_no_results_to_read(self):
        rows, _ = ar.run_query(FakeAthena(["SUCCEEDED"], statement="DDL"), "CREATE TABLE x", "s3://b/o/", "primary")
        self.assertEqual(rows, [])

    def test_failure_raises_with_reason(self):
        with self.assertRaisesRegex(RuntimeError, "TABLE_NOT_FOUND"):
            ar.run_query(FakeAthena(["FAILED"]), "SELECT 1", "s3://b/o/", "primary")


@unittest.skipUnless(DATASET and PRED, "dataset ou prédictions introuvables")
class SqlResultsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = pd.read_csv(DATASET)
        cls.pr = pd.read_csv(PRED)
        cls.test = cls.pr[cls.pr["split"] == "test"]
        cls.db = sqlite3.connect(":memory:")
        cls.ds.to_sql("dataset", cls.db, index=False)
        cls.pr.to_sql("predictions", cls.db, index=False)

    @classmethod
    def tearDownClass(cls):
        cls.db.close()

    def q(self, name):
        # SQLite n'a pas de « base firesense » : on retire le préfixe, le reste du SQL est identique à Athena.
        cur = self.db.execute(QUERIES[name].replace("firesense.", ""))
        return [c[0] for c in cur.description], cur.fetchall()

    def test_niveaux_test(self):
        _, rows = self.q("niveaux_test")
        exp = self.test.groupby("level")["label_d1"].agg(["count", "sum", "mean"])
        self.assertEqual(len(rows), 4)
        for level, n, fires, rate in rows:
            self.assertEqual(n, exp.loc[level, "count"])
            self.assertEqual(fires, exp.loc[level, "sum"])
            self.assertAlmostEqual(rate, round(100 * exp.loc[level, "mean"], 2), places=2)
        self.assertEqual([r[0] for r in rows], ["faible", "modéré", "élevé", "très élevé"])   # tri par taux croissant

    def test_concentration_test(self):
        _, [(zones_pct, fires_pct)] = self.q("concentration_test")
        high = self.test["level"].isin(["élevé", "très élevé"])
        self.assertAlmostEqual(zones_pct, round(100 * high.mean(), 1), places=1)
        self.assertAlmostEqual(fires_pct, round(100 * self.test.loc[high, "label_d1"].sum() / self.test["label_d1"].sum(), 1), places=1)

    def test_precision_top10(self):
        _, [(n, fires, rate)] = self.q("precision_top10_par_jour")
        t = self.test.copy()
        t["rang"] = t.groupby("date")["risk"].rank(method="first", ascending=False)
        top = t[t["rang"] <= 10]
        self.assertEqual(n, len(top))
        self.assertEqual(fires, top["label_d1"].sum())
        self.assertAlmostEqual(rate, round(100 * top["label_d1"].mean(), 2), places=2)
        self.assertGreater(rate, 100 * self.test["label_d1"].mean())        # mieux que le taux moyen

    def test_calibration_deciles(self):
        _, rows = self.q("calibration_par_decile")
        t = self.test.sort_values("risk", kind="mergesort")
        groups = np.array_split(np.arange(len(t)), 10)
        self.assertEqual(len(rows), 10)
        for (decile, n, mean_risk, observed), idx in zip(rows, groups):
            part = t.iloc[idx]
            self.assertEqual(n, len(part))
            self.assertAlmostEqual(mean_risk, round(100 * part["risk"].mean(), 2), places=2)
            self.assertAlmostEqual(observed, round(100 * part["label_d1"].mean(), 2), places=2)
        self.assertEqual([r[0] for r in rows], list(range(1, 11)))
        self.assertLess(rows[0][3], rows[-1][3])                             # le dernier décile a plus de feux

    def test_saisonnalite(self):
        _, rows = self.q("saisonnalite")
        d = self.ds.assign(mois=self.ds["date"].str[5:7]).groupby("mois")["label_d1"].agg(["count", "sum", "mean"])
        self.assertEqual([r[0] for r in rows], ["06", "07", "08", "09", "10"])
        for mois, n, fires, rate in rows:
            self.assertEqual(n, d.loc[mois, "count"])
            self.assertEqual(fires, d.loc[mois, "sum"])
            self.assertAlmostEqual(rate, round(100 * d.loc[mois, "mean"], 2), places=2)

    def test_zones_les_plus_touchees(self):
        _, rows = self.q("zones_les_plus_touchees")
        g = self.ds.groupby("zone_id")["label_d1"].agg(["sum", "count"]).reset_index()
        g = g.sort_values(["sum", "zone_id"], ascending=[False, True]).head(10)
        self.assertEqual([r[0] for r in rows], g["zone_id"].tolist())
        self.assertEqual([r[1] for r in rows], g["sum"].tolist())


if __name__ == "__main__":
    unittest.main()
