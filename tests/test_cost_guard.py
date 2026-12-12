"""Tests du gardien de coûts infra/firesense-cost-guard.yaml, SANS AWS.

Le code de la Lambda est EXTRAIT du fichier et exécuté avec de faux clients AWS : on teste donc exactement
ce qui sera déployé.

Lancer :  python -m unittest tests.test_cost_guard -v
"""
import os
import sys
import types
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

TEMPLATE = Path(__file__).resolve().parent.parent / "infra" / "firesense-cost-guard.yaml"
NOW = datetime.now(timezone.utc)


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


def hours_ago(hours):
    return NOW - timedelta(hours=hours)


class Paginator:
    def __init__(self, pages):
        self.pages = pages

    def paginate(self, **_):
        return iter(self.pages)


class FakeClient:
    """Un faux client : get_paginator renvoie les pages prévues, les autres appels sont enregistrés."""

    def __init__(self, pages=None, fail=None, extra=None):
        self.pages, self.calls, self.fail, self.extra = pages or {}, [], fail, extra or {}

    def get_paginator(self, name):
        if self.fail:
            raise RuntimeError("AccessDenied")
        return Paginator(self.pages.get(name, []))

    def __getattr__(self, name):
        def call(**kwargs):
            self.calls.append((name, kwargs))
            return self.extra.get(name, {})
        return call


def run_guard(sm=None, kinesis=None, ec2=None, sns=None, event=None):
    code = load_template()["Resources"]["GuardFunction"]["Properties"]["Code"]["ZipFile"]
    fakes = {"sagemaker": sm or FakeClient(), "kinesis": kinesis or FakeClient(),
             "ec2": ec2 or FakeClient(), "sns": sns or FakeClient()}
    saved_boto, saved_env = sys.modules.get("boto3"), dict(os.environ)
    sys.modules["boto3"] = types.SimpleNamespace(client=lambda service, **_: fakes[service])
    os.environ.update({"TOPIC_ARN": "arn:topic", "MAX_ENDPOINT_HOURS": "2", "MAX_STREAM_HOURS": "2",
                       "MAX_EC2_HOURS": "4", "MAX_TRAINING_HOURS": "3", "DRY_RUN": "false"})
    try:
        namespace = {}
        exec(compile(code, "guard", "exec"), namespace)
        return namespace["lambda_handler"](event or {}, None), fakes
    finally:
        os.environ.clear()
        os.environ.update(saved_env)
        if saved_boto is None:
            sys.modules.pop("boto3", None)
        else:
            sys.modules["boto3"] = saved_boto


def names(calls):
    return [name for name, _ in calls]


class GuardTests(unittest.TestCase):
    def test_deletes_only_old_firesense_endpoints(self):
        sm = FakeClient({"list_endpoints": [{"Endpoints": [
            {"EndpointName": "firesense-old", "EndpointStatus": "InService", "CreationTime": hours_ago(3)},
            {"EndpointName": "firesense-new", "EndpointStatus": "InService", "CreationTime": hours_ago(0.2)},
            {"EndpointName": "RedshiftLab", "EndpointStatus": "InService", "CreationTime": hours_ago(50)},
            {"EndpointName": "firesense-gone", "EndpointStatus": "Deleting", "CreationTime": hours_ago(9)}]}]})
        result, _ = run_guard(sm=sm)
        self.assertEqual(sm.calls, [("delete_endpoint", {"EndpointName": "firesense-old"})])
        self.assertEqual(result["actions"], ["endpoint SageMaker supprimé : firesense-old"])

    def test_stops_only_long_firesense_training_jobs(self):
        sm = FakeClient({"list_training_jobs": [{"TrainingJobSummaries": [
            {"TrainingJobName": "firesense-train-long", "CreationTime": hours_ago(4)},
            {"TrainingJobName": "firesense-train-short", "CreationTime": hours_ago(0.1)},
            {"TrainingJobName": "autre-job", "CreationTime": hours_ago(10)}]}]})
        run_guard(sm=sm)
        self.assertEqual(sm.calls, [("stop_training_job", {"TrainingJobName": "firesense-train-long"})])

    def test_deletes_only_old_firesense_streams(self):
        kinesis = FakeClient({"list_streams": [{"StreamNames": ["firesense-old", "firesense-new", "lab-stream"]}]})
        times = {"firesense-old": hours_ago(5), "firesense-new": hours_ago(0.1)}
        kinesis.describe_stream_summary = lambda StreamName: {
            "StreamDescriptionSummary": {"StreamCreationTimestamp": times[StreamName]}}
        run_guard(kinesis=kinesis)
        self.assertEqual(kinesis.calls, [("delete_stream", {"StreamName": "firesense-old", "EnforceConsumerDeletion": True})])

    def test_terminates_old_tagged_machines_only(self):
        ec2 = FakeClient({"describe_instances": [{"Reservations": [{"Instances": [
            {"InstanceId": "i-old", "LaunchTime": hours_ago(5)},
            {"InstanceId": "i-new", "LaunchTime": hours_ago(1)}]}]}]})
        run_guard(ec2=ec2)
        self.assertEqual(ec2.calls, [("terminate_instances", {"InstanceIds": ["i-old"]})])

    def test_dry_run_reports_without_deleting_or_emailing(self):
        sm = FakeClient({"list_endpoints": [{"Endpoints": [
            {"EndpointName": "firesense-old", "EndpointStatus": "InService", "CreationTime": hours_ago(3)}]}]})
        result, fakes = run_guard(sm=sm, event={"dry_run": True})
        self.assertTrue(result["dry_run"])
        self.assertEqual(len(result["actions"]), 1)
        self.assertEqual(sm.calls, [])
        self.assertEqual(fakes["sns"].calls, [])

    def test_sends_email_only_when_something_happened(self):
        _, fakes = run_guard()
        self.assertEqual(fakes["sns"].calls, [])
        sm = FakeClient({"list_endpoints": [{"Endpoints": [
            {"EndpointName": "firesense-old", "EndpointStatus": "InService", "CreationTime": hours_ago(3)}]}]})
        _, fakes = run_guard(sm=sm)
        self.assertEqual(names(fakes["sns"].calls), ["publish"])
        self.assertIn("firesense-old", fakes["sns"].calls[0][1]["Message"])
        self.assertLessEqual(len(fakes["sns"].calls[0][1]["Subject"]), 100)

    def test_a_failing_service_does_not_stop_the_others(self):
        ec2 = FakeClient({"describe_instances": [{"Reservations": [{"Instances": [
            {"InstanceId": "i-old", "LaunchTime": hours_ago(9)}]}]}]})
        result, _ = run_guard(sm=FakeClient(fail=True), ec2=ec2)
        self.assertEqual(names(ec2.calls), ["terminate_instances"])
        self.assertTrue(any("SageMaker" in e for e in result["errors"]))

    def test_nothing_to_do_returns_empty_lists(self):
        result, _ = run_guard()
        self.assertEqual((result["actions"], result["errors"]), ([], []))


class TemplateTests(unittest.TestCase):
    def setUp(self):
        self.template = load_template()
        self.resources = self.template["Resources"]

    def test_no_iam_resource_is_created(self):
        self.assertFalse([k for k, v in self.resources.items() if v["Type"].startswith("AWS::IAM::")])

    def test_runs_every_hour_and_is_enabled(self):
        rule = self.resources["GuardSchedule"]["Properties"]
        self.assertEqual(rule["ScheduleExpression"], "rate(1 hour)")
        self.assertEqual(rule["State"], "ENABLED")

    def test_function_name_and_handler(self):
        props = self.resources["GuardFunction"]["Properties"]
        self.assertTrue(props["FunctionName"].startswith("firesense-"))
        self.assertEqual(props["Handler"], "index.lambda_handler")

    def test_default_limits_are_short(self):
        params = self.template["Parameters"]
        self.assertLessEqual(params["MaxEndpointHours"]["Default"], 2)
        self.assertLessEqual(params["MaxStreamHours"]["Default"], 2)
        self.assertLessEqual(params["MaxEc2Hours"]["Default"], 4)

    def test_code_only_targets_the_firesense_prefix(self):
        code = self.resources["GuardFunction"]["Properties"]["Code"]["ZipFile"]
        self.assertIn('PREFIX = "firesense-"', code)
        self.assertEqual(code.count(".startswith(PREFIX)"), 3)   # endpoints, jobs, flux (EC2 : filtre par balise)
        self.assertIn('"Values": [PREFIX + "*"]', code)


if __name__ == "__main__":
    unittest.main()
