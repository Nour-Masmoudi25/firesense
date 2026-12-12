"""Tests du pipeline Step Functions infra/firesense-pipeline.yaml et de scripts/pipeline_run.py, SANS AWS.

- la structure de la machine à états est vérifiée (chaque état suivant existe, aucun état orphelin…) ;
- un petit simulateur la PARCOURT avec de faux services AWS, pour les 5 cas : modèle publié, modèle
  refusé, entraînement échoué, données absentes, évaluation en erreur ;
- le code de la Lambda d'évaluation est EXTRAIT du fichier et exécuté avec un faux SageMaker.

Lancer :  python -m unittest tests.test_pipeline -v
"""
import io
import json
import os
import re
import sys
import types
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / "infra" / "firesense-pipeline.yaml"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import pipeline_run  # noqa: E402
from scripts.sagemaker_tuning import METRICS  # noqa: E402

EXECUTION = "0b7c4f4e-9d3a-4c55-8a39-2f6f1d6c9a10"       # nom d'exécution par défaut = un UUID
JOB = f"firesense-pipe-{EXECUTION}"


def load_template():
    class Loader(yaml.SafeLoader):
        pass

    def tag(loader, suffix, node):
        if isinstance(node, yaml.ScalarNode):
            return {suffix: loader.construct_scalar(node)}
        if isinstance(node, yaml.SequenceNode):
            return {suffix: loader.construct_sequence(node)}
        return {suffix: loader.construct_mapping(node)}

    Loader.add_multi_constructor("!", tag)
    return yaml.load(TEMPLATE.read_text(encoding="utf-8"), Loader=Loader)


def definition():
    return load_template()["Resources"]["PipelineStateMachine"]["Properties"]["Definition"]


# ------------------------------------------------------------------ Lambda d'évaluation
class FakeSageMaker:
    def __init__(self, status="Completed", metrics=None):
        self.status = status
        self.metrics = {"valid_auc_pr": 0.1562, "valid_roc_auc": 0.87, "test_auc_pr": 0.1309} \
            if metrics is None else metrics

    def describe_training_job(self, TrainingJobName):
        return {"TrainingJobName": TrainingJobName, "TrainingJobStatus": self.status,
                "ModelArtifacts": {"S3ModelArtifacts": f"s3://bkt/pipeline/{TrainingJobName}/output/model.tar.gz"},
                "FinalMetricDataList": [{"MetricName": k, "Value": v, "Timestamp": 0}
                                        for k, v in self.metrics.items()]}


def load_lambda(fake, minimum="0.15"):
    code = load_template()["Resources"]["EvaluateFunction"]["Properties"]["Code"]["ZipFile"]
    namespace = {}
    saved = sys.modules.get("boto3")
    sys.modules["boto3"] = types.SimpleNamespace(client=lambda service: fake)
    os.environ["MIN_VALID_AUC_PR"] = minimum
    try:
        exec(compile(code, "lambda", "exec"), namespace)
    finally:
        if saved is not None:
            sys.modules["boto3"] = saved
        else:
            del sys.modules["boto3"]
    return namespace["lambda_handler"]


# ------------------------------------------------------------------ simulateur de la machine à états
def get_path(data, path):
    """Résout "$.a.b" (ou "$$.Execution.Name") dans un dictionnaire."""
    if path.startswith("$$."):
        data, path = {"Execution": {"Name": EXECUTION}}, path[3:]
    elif path.startswith("$."):
        path = path[2:]
    for key in path.split("."):
        data = data[key]
    return data


def intrinsic(expression, data):
    """Seul States.Format('texte {} {}', chemin, chemin) est utilisé dans cette machine."""
    match = re.fullmatch(r"States\.Format\('([^']*)',\s*(.*)\)", expression)
    assert match, f"fonction non gérée : {expression}"
    values = [get_path(data, part.strip()) for part in match.group(2).split(",")]
    return match.group(1).replace("{}", "%s") % tuple(values)


def resolve(parameters, data):
    """Remplace les clés « nom.$ » par la valeur trouvée dans l'entrée de l'état."""
    if isinstance(parameters, dict):
        out = {}
        for key, value in parameters.items():
            if key.endswith(".$"):
                out[key[:-2]] = intrinsic(value, data) if value.startswith("States.") else get_path(data, value)
            else:
                out[key] = resolve(value, data)
        return out
    if isinstance(parameters, list):
        return [resolve(item, data) for item in parameters]
    return parameters


def choose(state, data):
    for rule in state["Choices"]:
        value = get_path(data, rule["Variable"])
        if "StringEquals" in rule and value == rule["StringEquals"]:
            return rule["Next"]
        if "BooleanEquals" in rule and value is rule["BooleanEquals"]:
            return rule["Next"]
    return state["Default"]


def simulate(handlers, max_steps=60):
    """Parcourt la machine. handlers[nom d'état](paramètres) renvoie la réponse du service ou lève une erreur.
    Renvoie (liste des états visités, statut final)."""
    states, name, data, visited = definition()["States"], definition()["StartAt"], {}, []
    for _ in range(max_steps):
        visited.append(name)
        state = states[name]
        if state["Type"] == "Fail":
            return visited, "FAILED"
        if state["Type"] == "Succeed":
            return visited, "SUCCEEDED"
        if state["Type"] == "Choice":
            name = choose(state, data)
            continue
        if state["Type"] == "Wait":
            name = state["Next"]
            continue
        if state["Type"] == "Pass":
            data = {**data, state["ResultPath"][2:]: resolve(state["Parameters"], data)}
        else:                                                     # Task
            try:
                raw = handlers[name](resolve(state["Parameters"], data))
            except Exception as error:                            # noqa: BLE001
                catch = state["Catch"][0]
                data = {**data, catch["ResultPath"][2:]: {"Error": type(error).__name__}}
                name = catch["Next"]
                continue
            result = resolve(state["ResultSelector"], raw) if "ResultSelector" in state else raw
            data = {**data, state["ResultPath"][2:]: result} if "ResultPath" in state else data
        if state.get("End"):
            return visited, "SUCCEEDED"
        name = state["Next"]
    raise AssertionError("boucle infinie : " + " ".join(visited))


class Aws:
    """Faux services : enregistre les appels, et joue la suite d'états du job d'entraînement."""

    def __init__(self, training=("InProgress", "InProgress", "Completed"), metrics=None, dataset=True):
        self.calls, self.statuses, self.dataset = [], list(training), dataset
        self.sagemaker = FakeSageMaker(metrics=metrics)
        self.evaluate = load_lambda(self.sagemaker)

    def handlers(self):
        def record(name, answer=None):
            def call(parameters):
                self.calls.append((name, parameters))
                if callable(answer):
                    return answer(parameters)
                return answer if answer is not None else {}
            return call

        def head(parameters):
            self.calls.append(("CheckDataset", parameters))
            if not self.dataset:
                raise RuntimeError("Not Found")
            return {"ContentLength": 1}

        def describe(parameters):
            self.calls.append(("CheckTraining", parameters))
            return {"TrainingJobStatus": self.statuses.pop(0), "FailureReason": "x"}

        def evaluate(parameters):
            self.calls.append(("Evaluate", parameters))
            return {"Payload": self.evaluate(parameters["Payload"], None)}

        return {"CheckDataset": head, "TrainModel": record("TrainModel", {"TrainingJobArn": "arn"}),
                "CheckTraining": describe, "Evaluate": evaluate, "PublishModel": record("PublishModel"),
                "NotifyPublished": record("NotifyPublished"), "NotifyRejected": record("NotifyRejected"),
                "NotifyFailed": record("NotifyFailed")}

    def called(self, name):
        return [parameters for called, parameters in self.calls if called == name]


class StructureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.template = load_template()
        cls.machine = definition()
        cls.states = cls.machine["States"]

    def test_no_iam_and_schedule_disabled_by_default(self):
        self.assertFalse([r for r in self.template["Resources"].values() if r["Type"].startswith("AWS::IAM::")])
        self.assertEqual(self.template["Parameters"]["ScheduleState"]["Default"], "DISABLED")
        self.assertEqual(self.template["Resources"]["PipelineSchedule"]["Properties"]["State"], {"Ref": "ScheduleState"})

    def test_every_target_exists_and_no_orphan_state(self):
        reached, todo = set(), [self.machine["StartAt"]]
        while todo:
            name = todo.pop()
            if name in reached:
                continue
            self.assertIn(name, self.states, f"état inconnu : {name}")
            reached.add(name)
            state = self.states[name]
            todo += [state[key] for key in ("Next", "Default") if key in state]
            todo += [rule["Next"] for rule in state.get("Choices", [])]
            todo += [catch["Next"] for catch in state.get("Catch", [])]
        self.assertEqual(reached, set(self.states), "états jamais atteints")

    def test_each_state_ends_somewhere(self):
        for name, state in self.states.items():
            if state["Type"] in ("Succeed", "Fail", "Choice"):
                continue
            self.assertTrue(state.get("End") or "Next" in state, name)

    def test_every_task_has_a_catch_to_the_failure_email(self):
        for name, state in self.states.items():
            if state["Type"] == "Task" and not name.startswith("Notify"):
                self.assertEqual([c["Next"] for c in state["Catch"]], ["NotifyFailed"], name)
                self.assertEqual(state["Catch"][0]["ErrorEquals"], ["States.ALL"], name)

    def test_placeholders_are_all_defined(self):
        text = json.dumps(self.machine)
        used = set(re.findall(r"\$\{(\w+)\}", text))
        defined = set(self.template["Resources"]["PipelineStateMachine"]["Properties"]["DefinitionSubstitutions"])
        self.assertTrue(used)
        self.assertLessEqual(used, defined)

    def test_training_job_definition(self):
        params = self.states["TrainModel"]["Parameters"]
        hyper = {key: json.loads(value) for key, value in params["HyperParameters"].items()}
        self.assertEqual(hyper["model"], "logistic")
        self.assertEqual(hyper["sagemaker_program"], "sm_train.py")
        self.assertTrue(hyper["sagemaker_submit_directory"].endswith("code/firesense-tuning-source.tar.gz"))
        self.assertEqual(params["ResourceConfig"]["InstanceType"], "ml.m5.large")
        self.assertEqual(params["StoppingCondition"]["MaxRuntimeInSeconds"], 900)        # coût borné
        self.assertEqual(params["InputDataConfig"][0]["DataSource"]["S3DataSource"]["S3Uri"],
                         "s3://${Bucket}/train/dataset.csv.gz")

    def test_metric_definitions_match_the_tuning_script(self):
        sent = self.states["TrainModel"]["Parameters"]["AlgorithmSpecification"]["MetricDefinitions"]
        self.assertEqual(sent, METRICS)

    def test_training_job_name_is_valid_and_starts_with_firesense(self):
        name = resolve(self.states["NameJob"]["Parameters"], {})["job_name"]
        self.assertEqual(name, JOB)
        self.assertTrue(re.fullmatch(r"[a-zA-Z0-9](-*[a-zA-Z0-9]){0,62}", name))
        self.assertTrue(name.startswith("firesense-"))      # déclenche aussi l'e-mail de la pile firesense-mlops

    def test_email_subjects_are_ascii(self):
        for name in ("NotifyPublished", "NotifyRejected", "NotifyFailed"):
            self.assertTrue(self.states[name]["Parameters"]["Subject"].isascii(), name)

    def test_publication_goes_to_a_versioned_folder(self):
        key = resolve(self.states["PublishModel"]["Parameters"], {"run": {"job_name": JOB},
                                                                 "evaluation": {"model_source": "b/k"}})["Key"]
        self.assertEqual(key, f"models/pipeline/{JOB}/model.tar.gz")

    def test_loop_waits_before_asking_again(self):
        self.assertEqual(self.states["TrainingDone"]["Default"], "WaitForTraining")
        self.assertEqual(self.states["WaitForTraining"]["Next"], "CheckTraining")


class RunTests(unittest.TestCase):
    def test_model_published(self):
        aws = Aws()
        visited, status = simulate(aws.handlers())
        self.assertEqual(status, "SUCCEEDED")
        self.assertEqual(visited, ["CheckDataset", "NameJob", "TrainModel", "WaitForTraining", "CheckTraining",
                                   "TrainingDone", "WaitForTraining", "CheckTraining", "TrainingDone",
                                   "WaitForTraining", "CheckTraining", "TrainingDone", "Evaluate", "QualityGate",
                                   "PublishModel", "NotifyPublished"])
        copy = aws.called("PublishModel")[0]
        self.assertEqual(copy["CopySource"], f"bkt/pipeline/{JOB}/output/model.tar.gz")
        self.assertEqual(copy["Key"], f"models/pipeline/{JOB}/model.tar.gz")
        self.assertIn("publié", aws.called("NotifyPublished")[0]["Message"])
        self.assertEqual(aws.called("TrainModel")[0]["TrainingJobName"], JOB)
        self.assertEqual(aws.called("CheckTraining")[0]["TrainingJobName"], JOB)
        self.assertFalse(aws.called("NotifyFailed"))

    def test_bad_model_is_rejected_and_not_published(self):
        aws = Aws(training=("Completed",), metrics={"valid_auc_pr": 0.12, "test_auc_pr": 0.12})
        visited, status = simulate(aws.handlers())
        self.assertEqual(status, "SUCCEEDED")
        self.assertIn("NotifyRejected", visited)
        self.assertNotIn("PublishModel", visited)
        self.assertIn("REFUSÉ", aws.called("NotifyRejected")[0]["Message"])

    def test_failed_training_sends_failure_email(self):
        aws = Aws(training=("InProgress", "Failed"))
        visited, status = simulate(aws.handlers())
        self.assertEqual(status, "FAILED")
        self.assertEqual(visited[-3:], ["TrainingDone", "NotifyFailed", "PipelineFailed"])
        self.assertNotIn("Evaluate", visited)
        self.assertIn(EXECUTION, aws.called("NotifyFailed")[0]["Message"])

    def test_missing_dataset_stops_before_training(self):
        aws = Aws(dataset=False)
        visited, status = simulate(aws.handlers())
        self.assertEqual((visited, status), (["CheckDataset", "NotifyFailed", "PipelineFailed"], "FAILED"))
        self.assertFalse(aws.called("TrainModel"))

    def test_missing_metric_is_a_failure_not_a_publication(self):
        aws = Aws(training=("Completed",), metrics={"valid_roc_auc": 0.8})
        visited, status = simulate(aws.handlers())
        self.assertEqual(status, "FAILED")
        self.assertNotIn("PublishModel", visited)

    def test_stopped_training_is_a_failure(self):
        visited, status = simulate(Aws(training=("Stopped",)).handlers())
        self.assertEqual(status, "FAILED")


class EvaluateLambdaTests(unittest.TestCase):
    def test_threshold_is_inclusive_and_decides_on_validation(self):
        handler = load_lambda(FakeSageMaker(metrics={"valid_auc_pr": 0.15, "test_auc_pr": 0.01}), minimum="0.15")
        self.assertTrue(handler({"job": "j"}, None)["passed"])          # le très mauvais test ne bloque pas
        handler = load_lambda(FakeSageMaker(metrics={"valid_auc_pr": 0.1499, "test_auc_pr": 0.5}), minimum="0.15")
        self.assertFalse(handler({"job": "j"}, None)["passed"])         # le très bon test ne débloque pas

    def test_output_fields(self):
        out = load_lambda(FakeSageMaker())({"job": "j1"}, None)
        self.assertEqual(out["valid_auc_pr"], 0.1562)
        self.assertEqual(out["test_auc_pr"], 0.1309)
        self.assertEqual(out["model_source"], "bkt/pipeline/j1/output/model.tar.gz")
        self.assertIn("l'endpoint n'est pas redéployé", out["message"])

    def test_test_metric_may_be_absent(self):
        out = load_lambda(FakeSageMaker(metrics={"valid_auc_pr": 0.2}))({"job": "j"}, None)
        self.assertIsNone(out["test_auc_pr"])
        self.assertIn("non disponible", out["message"])

    def test_unfinished_job_raises(self):
        with self.assertRaises(RuntimeError):
            load_lambda(FakeSageMaker(status="InProgress"))({"job": "j"}, None)

    def test_metric_regexes_read_what_sm_train_prints(self):
        lines = "valid_auc_pr: 0.1562\nvalid_roc_auc: 0.8688\ntest_auc_pr: 0.1309\n"
        found = {m["Name"]: re.search(m["Regex"], lines).group(1) for m in METRICS}
        self.assertEqual(found, {"valid_auc_pr": "0.1562", "valid_roc_auc": "0.8688", "test_auc_pr": "0.1309"})


# ------------------------------------------------------------------ scripts/pipeline_run.py
class FakeSfn:
    def __init__(self, statuses=("RUNNING", "SUCCEEDED"), output=None, machines=("firesense-pipeline",)):
        self.statuses, self.output, self.machines, self.started = list(statuses), output, machines, None

    def get_paginator(self, name):
        pages = {"list_state_machines": [{"stateMachines": [{"name": n, "stateMachineArn": f"arn:sm:{n}"}
                                                             for n in self.machines]}],
                 "get_execution_history": [{"events": [
                     {"timestamp": datetime(2026, 12, 12, 21, 0, i, tzinfo=timezone.utc),
                      "stateEnteredEventDetails": {"name": step}}
                     for i, step in enumerate(["CheckDataset", "WaitForTraining", "CheckTraining", "WaitForTraining"])
                 ] + [{"timestamp": datetime(2026, 12, 12, 21, 1, tzinfo=timezone.utc), "type": "TaskSucceeded"}]}]}
        return types.SimpleNamespace(paginate=lambda **_: iter(pages[name]))

    def start_execution(self, **kwargs):
        self.started = kwargs
        return {"executionArn": "arn:exec:1"}

    def describe_execution(self, executionArn):
        status = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
        return {"status": status, "output": self.output}


class RunScriptTests(unittest.TestCase):
    def run_script(self, sfn, timeout=30):
        aws = types.SimpleNamespace(client=lambda service: sfn)
        args = types.SimpleNamespace(name="firesense-pipeline", timeout=timeout)
        out = io.StringIO()
        with redirect_stdout(out):
            status = pipeline_run.run(args, aws, pause=0)
        return status, out.getvalue()

    def test_starts_waits_and_prints_steps_and_result(self):
        output = json.dumps({"evaluation": {"valid_auc_pr": 0.1562, "test_auc_pr": 0.1309, "passed": True}})
        sfn = FakeSfn(output=output)
        status, text = self.run_script(sfn)
        self.assertEqual(status, "SUCCEEDED")
        self.assertEqual(sfn.started["stateMachineArn"], "arn:sm:firesense-pipeline")
        self.assertIn("21:00:00  CheckDataset", text)
        self.assertIn("(encore)", text)                       # WaitForTraining revu
        self.assertIn("AUC-PR validation : 0.1562 ; test : 0.1309 ; publié : True", text)

    def test_failed_status_is_reported(self):
        status, text = self.run_script(FakeSfn(statuses=("FAILED",)))
        self.assertEqual(status, "FAILED")
        self.assertIn("Statut final : FAILED", text)

    def test_timeout_leaves_execution_running(self):
        status, text = self.run_script(FakeSfn(statuses=("RUNNING",)), timeout=0)
        self.assertIsNone(status)
        self.assertIn("l'exécution continue", text)

    def test_unknown_state_machine(self):
        with self.assertRaises(SystemExit):
            pipeline_run.find_state_machine(FakeSfn(machines=("autre",)), "firesense-pipeline")


if __name__ == "__main__":
    unittest.main()
