import csv
import gzip
import io
import json
import unittest
from unittest.mock import Mock

from app.firesense_agent import Unavailable, dispatch
from ml.feature_names import FEATURES, FIRE_FEATURES


class FireSenseAgentTest(unittest.TestCase):
    def setUp(self):
        self.config = {"FIRESENSE_DATASET_URI": "s3://demo/train/dataset.csv.gz",
                       "FIRESENSE_ENDPOINT": "demo-endpoint", "FIRESENSE_BEDROCK_MODEL_ID": "demo-model"}
        self.aws = Mock()
        self.services = {name: Mock() for name in ("s3", "sagemaker-runtime", "bedrock-runtime")}
        self.aws.side_effect = self.services.__getitem__
        self.event = {"date": "2025-07-02", "zone_id": "Z000_001"}
        text = io.StringIO()
        writer = csv.DictWriter(text, fieldnames=["date", "zone_id", *FEATURES, *FIRE_FEATURES, "label_d1"])
        writer.writeheader()
        for zone, observed, future in (("Z000_001", 0, 1), ("Z000_002", 1, 0)):
            row = {column: 1 for column in FEATURES + FIRE_FEATURES}
            writer.writerow({**row, "date": self.event["date"], "zone_id": zone,
                             "fire_1d": observed, "label_d1": future})
        data = gzip.compress(text.getvalue().encode())
        self.services["s3"].get_object.side_effect = lambda **_: {"Body": io.BytesIO(data)}

    def give_scores(self, *predictions):
        body = io.BytesIO(json.dumps({"predictions": predictions}).encode())
        self.services["sagemaker-runtime"].invoke_endpoint.return_value = {"Body": body}

    def test_bedrock_can_choose_a_tool_but_cannot_supply_the_score(self):
        self.give_scores({"risk": 0.031, "level": "modéré"})
        self.services["bedrock-runtime"].converse.return_value = {
            "stopReason": "tool_use", "output": {"message": {"content": [
                {"text": "J'invente un risque de 99%."},
                {"toolUse": {"name": "risque_zone", "input": {"zone_id": "Z000_002", "risk": 0.99}}},
            ]}},
        }
        response = dispatch({**self.event, "question": "Risque demain ?"}, self.aws, self.config)
        self.assertEqual(response["predictions"], [{"zone_id": "Z000_001", "risk": 0.031, "level": "modéré"}])
        self.assertEqual(response["date_cible"], "2025-07-03")
        records = json.loads(self.services["sagemaker-runtime"].invoke_endpoint.call_args.kwargs["Body"])["records"]
        self.assertEqual(set(records[0]), set(FEATURES + FIRE_FEATURES))
        self.assertEqual(len(records), 1)

    def test_bulletin_uses_one_call_for_all_zones(self):
        self.give_scores({"risk": 0.02, "level": "faible"}, {"risk": 0.09, "level": "élevé"})
        response = dispatch({**self.event, "action": "bulletin_journalier"}, self.aws, self.config)
        self.assertEqual([row["zone_id"] for row in response["predictions"]], ["Z000_002", "Z000_001"])
        self.assertEqual(response["zone_demandee"], {"zone_id": "Z000_001", "risk": 0.02, "level": "faible"})
        self.services["sagemaker-runtime"].invoke_endpoint.assert_called_once()
        self.services["bedrock-runtime"].converse.assert_not_called()

    def test_historical_detection_uses_day_j_instead_of_the_label(self):
        response = dispatch({**self.event, "action": "feux_actifs"}, self.aws, self.config)
        self.assertEqual(response["zones_detectees"], ["Z000_002"])
        self.services["sagemaker-runtime"].invoke_endpoint.assert_not_called()

    def test_missing_endpoint_returns_no_prediction(self):
        with self.assertRaisesRegex(Unavailable, "Prévision indisponible"):
            dispatch({**self.event, "action": "risque_zone"}, self.aws, {**self.config, "FIRESENSE_ENDPOINT": ""})
        self.services["sagemaker-runtime"].invoke_endpoint.assert_not_called()

    def test_bedrock_free_text_without_tool_is_rejected(self):
        self.services["bedrock-runtime"].converse.return_value = {
            "stopReason": "end_turn", "output": {"message": {"content": [{"text": "Risque élevé."}]}},
        }
        with self.assertRaisesRegex(Unavailable, "Choisissez une action"):
            dispatch({**self.event, "question": "Risque demain ?"}, self.aws, self.config)
        self.services["sagemaker-runtime"].invoke_endpoint.assert_not_called()

    def test_prevention_search_has_source(self):
        response = dispatch({"action": "chercher_prevention", "question": "mégots"}, self.aws, self.config)
        self.assertEqual(len(response["conseils"]), 1)
        self.assertTrue(response["conseils"][0]["source"].startswith("https://"))
        self.aws.assert_not_called()


if __name__ == "__main__":
    unittest.main()
