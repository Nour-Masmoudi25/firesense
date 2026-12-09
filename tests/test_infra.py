"""Tests du fichier CloudFormation infra/firesense-mlops.yaml, SANS AWS.

Ils vérifient (1) la structure du fichier et (2) le code de la Lambda, EXTRAIT du fichier et exécuté avec un
faux client SageMaker : on teste donc exactement le code qui sera déployé.

Lancer :  python -m unittest tests.test_infra -v
"""
import sys
import time
import types
import unittest
from pathlib import Path

import yaml

TEMPLATE = Path(__file__).resolve().parent.parent / "infra" / "firesense-mlops.yaml"


def load_template():
    """Charge le YAML CloudFormation (les balises !Ref, !GetAtt… sont gardées comme texte)."""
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


# Réponse réaliste de describe_training_job : champs à recopier + champs "résultat" à NE PAS recopier
FAKE_DESCRIBE = {
    "TrainingJobName": "firesense-train-REF", "TrainingJobArn": "arn:...", "TrainingJobStatus": "Completed",
    "SecondaryStatus": "Completed", "CreationTime": "2026-12-09", "TrainingStartTime": "x", "TrainingEndTime": "y",
    "BillableTimeInSeconds": 68, "ModelArtifacts": {"S3ModelArtifacts": "s3://b/old/model.tar.gz"},
    "FailureReason": "", "LastModifiedTime": "z",
    "AlgorithmSpecification": {"TrainingImage": "img", "TrainingInputMode": "File"},
    "RoleArn": "arn:aws:iam::1:role/LabRole",
    "InputDataConfig": [{"ChannelName": "train", "DataSource": {"S3DataSource": {"S3Uri": "s3://b/train/dataset.csv.gz"}}}],
    "OutputDataConfig": {"S3OutputPath": "s3://b/training"},
    "ResourceConfig": {"InstanceType": "ml.m5.large", "InstanceCount": 1, "VolumeSizeInGB": 10},
    "StoppingCondition": {"MaxRuntimeInSeconds": 900},
    "HyperParameters": {"a": "1"}, "Environment": {}, "EnableNetworkIsolation": False,
    "EnableInterContainerTrafficEncryption": False, "EnableManagedSpotTraining": False,
}


class FakeSageMaker:
    def __init__(self, status="Completed"):
        self.created = None
        self.status = status

    def describe_training_job(self, TrainingJobName):
        return {**FAKE_DESCRIBE, "TrainingJobStatus": self.status}

    def create_training_job(self, **kwargs):
        self.created = kwargs


def load_lambda(fake):
    """Exécute le code de la Lambda tiré du fichier CloudFormation, avec un faux boto3."""
    code = load_template()["Resources"]["RetrainFunction"]["Properties"]["Code"]["ZipFile"]
    fake_boto3 = types.SimpleNamespace(client=lambda service: fake)
    namespace = {}
    saved = sys.modules.get("boto3")
    sys.modules["boto3"] = fake_boto3
    try:
        exec(compile(code, "lambda", "exec"), namespace)
    finally:
        if saved is not None:
            sys.modules["boto3"] = saved
        else:
            del sys.modules["boto3"]
    return namespace["lambda_handler"]


class TemplateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = load_template()
        cls.res = cls.t["Resources"]

    def test_resources_present(self):
        types_ = {name: r["Type"] for name, r in self.res.items()}
        self.assertEqual(types_, {
            "AlertsTopic": "AWS::SNS::Topic", "AlertsTopicPolicy": "AWS::SNS::TopicPolicy",
            "RetrainFunction": "AWS::Lambda::Function", "RetrainSchedule": "AWS::Events::Rule",
            "RetrainPermission": "AWS::Lambda::Permission", "JobStateRule": "AWS::Events::Rule",
            "RetrainErrorsAlarm": "AWS::CloudWatch::Alarm"})

    def test_no_iam_resources_created(self):
        """Learner Lab : pas de création de rôle. On réutilise LabRole."""
        self.assertFalse([r for r in self.res.values() if r["Type"].startswith("AWS::IAM::")])

    def test_schedule_disabled_by_default(self):
        self.assertEqual(self.t["Parameters"]["ScheduleState"]["Default"], "DISABLED")

    def test_parameters(self):
        self.assertEqual(set(self.t["Parameters"]), {"AlertEmail", "RoleArn", "ReferenceJob", "ScheduleState"})

    def test_alert_rule_only_for_firesense_jobs(self):
        detail = self.res["JobStateRule"]["Properties"]["EventPattern"]["detail"]
        self.assertEqual(detail["TrainingJobName"], [{"prefix": "firesense-"}])
        self.assertEqual(set(detail["TrainingJobStatus"]), {"Completed", "Failed", "Stopped"})

    def test_permission_matches_schedule(self):
        p = self.res["RetrainPermission"]["Properties"]
        self.assertEqual(p["Principal"], "events.amazonaws.com")
        self.assertEqual(p["SourceArn"], {"GetAtt": "RetrainSchedule.Arn"})


class LambdaTests(unittest.TestCase):
    def setUp(self):
        import os
        os.environ["REFERENCE_JOB"] = "firesense-train-REF"       # CloudFormation la fournit en vrai

    def test_clones_reference_job_without_result_fields(self):
        fake = FakeSageMaker()
        out = load_lambda(fake)({}, None)
        sent = fake.created
        self.assertTrue(sent["TrainingJobName"].startswith("firesense-retrain-"))
        self.assertEqual(out["started"], sent["TrainingJobName"])
        # champs recopiés
        for key in ["AlgorithmSpecification", "RoleArn", "InputDataConfig", "OutputDataConfig", "ResourceConfig", "StoppingCondition"]:
            self.assertEqual(sent[key], FAKE_DESCRIBE[key])
        # champs "résultat" jamais recopiés (SageMaker les refuserait)
        for key in ["TrainingJobStatus", "ModelArtifacts", "BillableTimeInSeconds", "FailureReason", "CreationTime", "TrainingJobArn"]:
            self.assertNotIn(key, sent)

    def test_job_name_is_a_valid_sagemaker_name(self):
        fake = FakeSageMaker()
        load_lambda(fake)({}, None)
        name = fake.created["TrainingJobName"]
        self.assertRegex(name, r"^firesense-retrain-\d{8}-\d{6}$")
        self.assertLessEqual(len(name), 63)

    def test_refuses_unfinished_reference_job(self):
        fake = FakeSageMaker(status="Failed")
        with self.assertRaises(RuntimeError):
            load_lambda(fake)({}, None)
        self.assertIsNone(fake.created)                      # aucun job lancé

    def test_reads_reference_from_environment(self):
        self.assertEqual(load_lambda(FakeSageMaker())({}, None)["copied_from"], "firesense-train-REF")


if __name__ == "__main__":
    unittest.main()
