"""Tests hors ligne du réglage d'hyperparamètres (aucun appel AWS).

Ils vérifient : le script d'entraînement (réglages lus comme SageMaker les envoie), la construction des demandes
envoyées à SageMaker, et le bilan (classement, corrélation, verdict).

Lancer :  python -m unittest tests.test_tuning -v
"""
import io
import json
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ml import sm_train
from ml.feature_names import FEATURES, FIRE_FEATURES
from scripts import sagemaker_tuning as tuning

ROOT = Path(__file__).resolve().parents[1]
ARGS = SimpleNamespace(bucket="b", role_arn="arn:aws:iam::1:role/LabRole", region="us-east-1",
                       max_jobs=20, max_parallel=2)


class TrainScriptTests(unittest.TestCase):
    def test_defaults_are_the_deployed_logistic_regression(self):
        params = sm_train.resolve_params({k: v for k, v in sm_train.DEFAULTS.items()}, {})
        model = sm_train.make_model(params)
        self.assertEqual(type(model.steps[-1][1]).__name__, "LogisticRegression")
        self.assertEqual(model.steps[-1][1].C, 1.0)
        self.assertIsNone(model.steps[-1][1].class_weight)

    def test_sagemaker_hyperparameters_override_the_command_line(self):
        cli = dict(sm_train.DEFAULTS, learning_rate="0.5")
        params = sm_train.resolve_params(cli, {"learning_rate": 0.05, "model": "hgb", "inconnu": 1})
        self.assertEqual((params["learning_rate"], params["model"]), (0.05, "hgb"))
        self.assertNotIn("inconnu", params)

    def test_reads_json_encoded_and_plain_values(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "hyperparameters.json"
            path.write_text(json.dumps({"model": '"hgb"', "learning_rate": "0.05", "max_depth": "4",
                                        "class_weight": "none"}), encoding="utf-8")
            hp = sm_train.read_hyperparameters(path)
        self.assertEqual(hp, {"model": "hgb", "learning_rate": 0.05, "max_depth": 4, "class_weight": "none"})

    def test_missing_file_means_no_override(self):
        self.assertEqual(sm_train.read_hyperparameters("/n/existe/pas.json"), {})

    def test_hgb_model_is_built_from_the_parameters(self):
        params = dict(sm_train.DEFAULTS, model="hgb", learning_rate=0.05, max_depth=4, max_leaf_nodes=20)
        model = sm_train.make_model(params)
        self.assertEqual((model.learning_rate, model.max_depth, model.max_leaf_nodes), (0.05, 4, 20))
        self.assertFalse(model.early_stopping)

    def test_script_runs_end_to_end_and_prints_the_metrics_sagemaker_reads(self):
        rng = np.random.default_rng(0)
        feats = FEATURES + FIRE_FEATURES
        n = 600
        data = pd.DataFrame(rng.normal(size=(n, len(feats))), columns=feats)
        data["date"] = "2024-08-01"
        data["split"] = ["train"] * 400 + ["valid"] * 100 + ["test"] * 100
        data["label_d1"] = (data["tmax"] + rng.normal(size=n) > 1).astype(int)
        with tempfile.TemporaryDirectory() as folder:
            data.to_csv(Path(folder) / "dataset.csv.gz", index=False)
            out = subprocess.run([sys.executable, str(ROOT / "ml" / "sm_train.py"), "--train", folder,
                                  "--model-dir", str(Path(folder) / "m"), "--model", "hgb", "--max-depth", "3"],
                                 capture_output=True, text=True, cwd=ROOT)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertTrue((Path(folder) / "m" / "risk_model.joblib").exists())
        for regex in tuning.METRICS:
            import re
            self.assertRegex(out.stdout, regex["Regex"].replace("([0-9\\.]+)", "[0-9.]+"))


class RequestTests(unittest.TestCase):
    def test_source_archive_has_the_training_script_at_its_root(self):
        with tarfile.open(fileobj=io.BytesIO(tuning.source_archive()), mode="r:gz") as archive:
            names = archive.getnames()
        self.assertIn("sm_train.py", names)
        self.assertIn("build_dataset.py", names)

    def test_static_hyperparameters_are_json_encoded_strings(self):
        static = tuning.static_hyperparameters("s3://b/code/x.tar.gz", "us-east-1")
        self.assertEqual(json.loads(static["sagemaker_program"]), "sm_train.py")
        self.assertEqual(json.loads(static["sagemaker_submit_directory"]), "s3://b/code/x.tar.gz")
        self.assertEqual(json.loads(static["model"]), "hgb")
        self.assertTrue(all(isinstance(v, str) for v in static.values()))

    def test_tuned_parameters_are_not_also_fixed(self):
        static = tuning.static_hyperparameters("s3://b/x", "us-east-1")
        ranges = tuning.parameter_ranges()
        tuned = [r["Name"] for group in ranges.values() for r in group]
        self.assertFalse(set(tuned) & set(static))
        self.assertTrue(set(tuned) <= set(sm_train.DEFAULTS))

    def test_ranges_are_well_formed(self):
        for group in tuning.parameter_ranges().values():
            for r in group:
                self.assertLess(float(r["MinValue"]), float(r["MaxValue"]))
                self.assertIsInstance(r["MinValue"], str)

    def test_tuning_request_shape_and_limits(self):
        request = tuning.tuning_request("image:1", ARGS, "s3://b/code/x.tar.gz")
        config = request["HyperParameterTuningJobConfig"]
        self.assertEqual(config["HyperParameterTuningJobObjective"], {"Type": "Maximize", "MetricName": "valid_auc_pr"})
        self.assertEqual(config["ResourceLimits"], {"MaxNumberOfTrainingJobs": 20, "MaxParallelTrainingJobs": 2})
        self.assertLessEqual(len(request["HyperParameterTuningJobName"]), 32)
        self.assertFalse(request["HyperParameterTuningJobName"].startswith("firesense-"))   # pas 20 e-mails d'alerte
        definition = request["TrainingJobDefinition"]
        self.assertEqual(definition["StoppingCondition"]["MaxRuntimeInSeconds"], 900)
        self.assertEqual(definition["AlgorithmSpecification"]["TrainingImage"], "image:1")
        self.assertNotIn("ContainerEntrypoint", definition["AlgorithmSpecification"])   # interdit pour un réglage
        self.assertIn("MetricDefinitions", definition["AlgorithmSpecification"])

    def test_smoke_job_uses_the_same_setup_and_one_fixed_trial(self):
        request = tuning.smoke_request("image:1", ARGS, "s3://b/code/x.tar.gz")
        self.assertTrue(request["TrainingJobName"].startswith("firesense-smoke-"))
        self.assertEqual(request["HyperParameters"]["learning_rate"], "0.05")
        self.assertEqual(json.loads(request["HyperParameters"]["model"]), "hgb")

    def test_cost_is_bounded_and_small(self):
        self.assertLess(tuning.worst_case_cost(20), 1.0)


class ReportTests(unittest.TestCase):
    def rows(self, pairs):
        return [{"job": f"j{i}", "valid": v, "test": t, "learning_rate": "0.1"} for i, (v, t) in enumerate(pairs)]

    def test_ranks_average_ties(self):
        self.assertEqual(tuning.ranks([10, 20, 20, 30]), [1.0, 2.5, 2.5, 4.0])

    def test_spearman_perfect_and_inverse(self):
        self.assertAlmostEqual(tuning.spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        self.assertAlmostEqual(tuning.spearman([1, 2, 3, 4], [40, 30, 20, 10]), -1.0)
        self.assertIsNone(tuning.spearman([1, 2], [1, 2]))

    def test_verdict_keeps_logistic_when_validation_gain_vanishes_on_test(self):
        rows, rho, verdict = tuning.summarize(self.rows([(0.186, 0.126), (0.176, 0.127), (0.170, 0.128)]))
        self.assertEqual(rows[0]["valid"], 0.186)
        self.assertIn("on garde la régression logistique", verdict)
        self.assertLess(rho, 0)

    def test_verdict_flags_a_real_gain_for_confirmation(self):
        _, _, verdict = tuning.summarize(self.rows([(0.19, 0.14), (0.18, 0.135), (0.17, 0.13)]))
        self.assertIn("à confirmer", verdict)

    def test_summary_ignores_trials_without_metrics(self):
        rows, _, _ = tuning.summarize(self.rows([(0.18, 0.13)]) + [{"job": "x", "valid": None, "test": None}])
        self.assertEqual(len(rows), 1)

    def test_empty_summary(self):
        self.assertEqual(tuning.summarize([])[2], "Aucun essai terminé avec ses métriques.")


if __name__ == "__main__":
    unittest.main()
