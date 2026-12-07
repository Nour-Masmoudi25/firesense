"""Tests de l'agent local (sans réseau : le LLM est simulé).  Lancer :  python -m unittest tests.test_local_agent -v"""
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agent"))
import core  # noqa: E402
import llm_groq  # noqa: E402
from fire_tools import Backend  # noqa: E402


def make_predictions(path):
    rows = []
    for d in ("2025-07-02", "2025-07-03"):
        for z, risk, lvl, fire in (("Z001_001", 0.0359, "modéré", 1), ("Z001_002", 0.2, "très élevé", 0), ("Z001_003", 0.005, "faible", 0)):
            rows.append(dict(date=d, zone_id=z, lat=36.0, lon=9.0, split="test", risk=risk, level=lvl,
                             label_d1=int(lvl != "faible"), fire_1d=fire, fire_3d=0, fire_7d=0, nbr_fire_1d=0, nbr_fire_7d=0))
    pd.DataFrame(rows).to_csv(path, index=False)


def tool_call(name, args):
    return {"content": "", "tool_calls": [{"id": "c1", "type": "function",
                                           "function": {"name": name, "arguments": json.dumps(args)}}]}


class AgentTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.mkdtemp()
        self.pred = Path(tmp) / "p.csv"
        make_predictions(self.pred)
        self.backend = Backend(str(self.pred), str(ROOT / "agent/rag/guide.json"))
        self.ctx = {"date": "2025-07-02", "zone": "Z001_001"}

    def test_tools_return_formatted_numbers(self):
        r = self.backend.risque_zone("Z001_001", "2025-07-02")
        self.assertEqual((r["niveau"], r["risque"], r["jour_cible"]), ("modéré", "3.6 %", "2025-07-03"))
        self.assertIn("error", self.backend.risque_zone("Z999_999", "2025-07-02"))
        self.assertIn("error", self.backend.risque_zone("Z001_001", "2030-01-01"))
        top = self.backend.top_zones("2025-07-02", 2)
        self.assertEqual(top["plus_a_risque"][0]["zone"], "Z001_002")

    def test_guide_search_has_sources(self):
        r = self.backend.conseils_prevention("Que faire avec un barbecue ?")
        self.assertTrue(r["conseils"] and all(c["source"].startswith("https://") for c in r["conseils"]))
        self.assertEqual(self.backend.conseils_prevention("jeter un mégot")["conseils"][0]["conseil"][:14], "Ne jetez jamai")

    def test_without_llm_routing(self):
        self.assertEqual(core.ask("Que dois-je faire pour un barbecue ?", self.ctx, self.backend, use_llm=False)["tools"][0][0], "conseils_prevention")
        self.assertEqual(core.ask("Peut-on avoir confiance dans ces niveaux ?", self.ctx, self.backend, use_llm=False)["tools"][0][0], "niveaux_fiabilite")
        out = core.ask("Et pour Z001_002 ?", self.ctx, self.backend, use_llm=False)
        self.assertIn("très élevé", out["answer"])
        self.assertEqual(core.ask("Quelles zones sont les plus à risque ?", self.ctx, self.backend, use_llm=False)["tools"][0][0], "top_zones")

    def test_llm_path_accepts_grounded_answer(self):
        replies = [tool_call("risque_zone", {}), {"content": "La zone Z001_001 est au niveau modéré avec un risque de 3.6 %."}]
        with patch.object(llm_groq, "chat", side_effect=replies):
            out = core.ask("Quel est le risque ici ?", self.ctx, self.backend)
        self.assertEqual(out["mode"], "LLM (Groq) + outils")

    def test_llm_invented_number_is_rejected(self):
        replies = [tool_call("risque_zone", {}), {"content": "Le risque est de 42 % demain."}]
        with patch.object(llm_groq, "chat", side_effect=replies):
            out = core.ask("Quel est le risque ici ?", self.ctx, self.backend)
        self.assertEqual(out["mode"], "sans LLM (gabarit)")
        self.assertIn("rejetée", out["note"])
        self.assertIn("3.6 %", out["answer"])

    def test_llm_answer_without_tool_is_rejected(self):
        with patch.object(llm_groq, "chat", return_value={"content": "Le risque est de 3.6 %."}):
            out = core.ask("Quel est le risque ?", self.ctx, self.backend)
        self.assertEqual(out["mode"], "sans LLM (gabarit)")

    def test_llm_unavailable_falls_back(self):
        with patch.object(llm_groq, "chat", side_effect=llm_groq.LLMUnavailable("limite Groq atteinte (429)")):
            out = core.ask("Quel est le risque pour Z001_002 ?", self.ctx, self.backend)
        self.assertIn("429", out["note"])
        self.assertIn("très élevé", out["answer"])

    def test_example_key_does_not_make_a_network_request(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": "votre_cle_ici"}), patch("requests.post") as post:
            self.assertIsNone(llm_groq.get_api_key())
            with self.assertRaisesRegex(llm_groq.LLMUnavailable, "GROQ_API_KEY absente"):
                llm_groq.chat([])
        post.assert_not_called()

    def test_llm_check_requires_the_prevention_tool(self):
        replies = [{"content": "Conseils généraux."}, tool_call("conseils_prevention", {})]
        with patch.object(llm_groq, "chat", side_effect=replies), redirect_stdout(io.StringIO()):
            self.assertEqual(core.check_llm(), 1)
            self.assertEqual(core.check_llm(), 0)

    def test_bad_tool_arguments_do_not_crash(self):
        replies = [tool_call("risque_zone", {"zone_id": "ZZZ", "date": "pas-une-date"}),
                   {"content": "Zone inconnue : je ne peux pas répondre."}]
        with patch.object(llm_groq, "chat", side_effect=replies):
            out = core.ask("Risque de ZZZ ?", self.ctx, self.backend)
        self.assertIn("error", out["tools"][0][2])

    def test_wrong_date_in_llm_answer_is_rejected(self):
        # Cas réel : prévision faite le 2025-07-02 (cible : 3 juillet), le LLM avait écrit « le 4 juillet »
        bad = [tool_call("risque_zone", {}), {"content": "Pour le 4 juillet, la zone Z001_001 est au niveau modéré (3.6 %)."}]
        with patch.object(llm_groq, "chat", side_effect=bad):
            out = core.ask("Quel est le risque ici ?", self.ctx, self.backend)
        self.assertEqual(out["mode"], "sans LLM (gabarit)")
        good = [tool_call("risque_zone", {}), {"content": "Pour le 3 juillet 2025, la zone Z001_001 est au niveau modéré (3.6 %)."}]
        with patch.object(llm_groq, "chat", side_effect=good):
            out = core.ask("Quel est le risque ici ?", self.ctx, self.backend)
        self.assertEqual(out["mode"], "LLM (Groq) + outils")

    def test_llm_cannot_change_the_date(self):
        # Le LLM demande "demain" (2025-07-03) : l'outil doit quand même répondre pour la date choisie (2025-07-02)
        replies = [tool_call("risque_zone", {"date": "2025-07-03"}), {"content": "Niveau modéré, 3.6 % pour le 3 juillet."}]
        with patch.object(llm_groq, "chat", side_effect=replies):
            out = core.ask("Quel est le risque ici ?", self.ctx, self.backend)
        self.assertEqual(out["tools"][0][2]["prevision_faite_le"], "2025-07-02")

    def test_unicode_hyphen_date_is_checked(self):
        bad = [tool_call("risque_zone", {}), {"content": "Prévision faite le 2025\u201103\u201103, risque 3.6 %."}]
        with patch.object(llm_groq, "chat", side_effect=bad):
            out = core.ask("Quel est le risque ici ?", self.ctx, self.backend)
        self.assertEqual(out["mode"], "sans LLM (gabarit)")

    def test_citation_marks_are_removed(self):
        replies = [tool_call("risque_zone", {}), {"content": "Niveau modéré, 3.6 %\u3010risque_zone\u3011."}]
        with patch.object(llm_groq, "chat", side_effect=replies):
            out = core.ask("Quel est le risque ici ?", self.ctx, self.backend)
        self.assertNotIn("\u3010", out["answer"])

    def test_null_arguments_use_the_selected_zone(self):
        # Cas réel : le LLM envoie zone_id = null parce que la zone est déjà choisie dans l'interface
        replies = [tool_call("risque_zone", {"zone_id": None}), {"content": "Niveau modéré, risque 3.6 %."}]
        with patch.object(llm_groq, "chat", side_effect=replies):
            out = core.ask("Quel est le risque ici ?", self.ctx, self.backend)
        self.assertEqual(out["tools"][0][2]["zone"], "Z001_001")
        self.assertEqual(self.backend.call("top_zones", {"n": None}, self.ctx)["nb_zones_evaluees"], 3)

    def test_out_of_scope_question_gets_a_clear_answer(self):
        out = core.ask("Quel temps fera-t-il demain ?", self.ctx, self.backend, use_llm=False)
        self.assertEqual(out["tools"], [])
        self.assertIn("Je ne peux répondre", out["answer"])
        self.assertNotIn("Z001_001", out["answer"])      # ne doit PAS répondre sur la zone choisie
        # LLM qui répond sans outil à une question hors sujet : même réponse claire, avec une note
        with patch.object(llm_groq, "chat", return_value={"content": "Il fera beau."}):
            out = core.ask("Quel temps fera-t-il demain ?", self.ctx, self.backend)
        self.assertIn("Je ne peux répondre", out["answer"])
        self.assertTrue(out["note"])


if __name__ == "__main__":
    unittest.main()
