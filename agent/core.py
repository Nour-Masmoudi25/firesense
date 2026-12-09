"""L'agent FireSense : un LLM qui choisit des outils et explique leurs résultats, avec un filet de sécurité.

Déroulement pour une question :
  1. Le LLM (Groq) reçoit la question + les 4 outils. Il appelle un ou plusieurs outils.
  2. Python exécute les outils (fire_tools.py) et renvoie les résultats au LLM.
  3. Le LLM rédige une réponse en français.
  4. CONTRÔLE : tout pourcentage cité doit figurer dans les résultats des outils. Sinon la réponse
     du LLM est rejetée et on affiche une réponse construite par un gabarit (sans LLM).
Le mode sans LLM (--no-llm, ou clé absente, ou limite Groq atteinte) marche toujours.

Usage :
  python agent/core.py "Quelles sont les zones les plus à risque ?" --date 2025-07-02 --zone Z009_012
  python agent/core.py "Que dois-je faire avec un barbecue ?" --no-llm
  python agent/core.py --check-llm        # vérifie la clé Groq et l'appel d'outils
"""
import argparse
import json
import re
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm_groq  # noqa: E402
from fire_tools import TOOL_SPECS, Backend  # noqa: E402

MAX_ROUNDS = 3
SYSTEM = (
    "Tu es l'assistant FireSense Tunisie. Règles : "
    "1) Tu ne prédis RIEN toi-même : pour tout risque, appelle un outil. "
    "2) Recopie les chiffres EXACTEMENT comme les outils les donnent (ne les arrondis pas, n'en invente pas). "
    "3) Le risque est un niveau relatif de détection d'un feu le lendemain, jamais une certitude. "
    "4) Pour les conseils de prévention uniquement, cite l'adresse (source) donnée par l'outil ; pas de « Source » ailleurs. "
    "La date de prévision est celle de la date de référence : ne la change jamais. "
    "5) Réponds en français, 5 phrases maximum. 6) Si un outil renvoie une erreur, dis-le simplement. "
    "Date de référence : {date}. Zone sélectionnée : {zone}."
)


# --------------------------------------------------------------- contrôle des chiffres
def numbers(text):
    out = set()
    for m in re.finditer(r"\d+(?:[.,]\d+)?", text):
        out.add(round(float(m.group().replace(",", ".")), 4))
    return out


MONTHS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août",
          "septembre", "octobre", "novembre", "décembre"]
FR_DATE = re.compile(r"\b(\d{1,2})(?:er)?\s+(" + "|".join(MONTHS) + r")(?:\s+\d{4})?", re.I)
ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def dates_are_known(answer, allowed_text):
    """Toute date citée (« 3 juillet » ou 2025-07-03) doit être la date de prévision, le jour cible, ou une date
    de la question. Ce contrôle est né de deux vrais essais où le LLM avait écrit « le 4 juillet » : il avait choisi
    lui-même la date. On normalise aussi les tirets Unicode (‑ – −) que le LLM utilise parfois dans les dates."""
    answer = re.sub("[\u2010\u2011\u2012\u2013\u2212]", "-", answer)
    known = {(int(d), int(m)) for _, m, d in re.findall(r"(\d{4})-(\d{2})-(\d{2})", allowed_text)}
    for d, name in FR_DATE.findall(answer):
        if (int(d), MONTHS.index(name.casefold()) + 1) not in known:
            return False
    for _, m, d in re.findall(r"(\d{4})-(\d{2})-(\d{2})", answer):
        if (int(d), int(m)) not in known:
            return False
    return True


def _next_day(iso):
    try:
        return (date.fromisoformat(iso) + timedelta(days=1)).isoformat()
    except (TypeError, ValueError):
        return ""


def answer_is_grounded(answer, tool_results, question, ctx):
    """Vrai si : (1) les dates citées sont connues, (2) les pourcentages viennent des outils,
    (3) les autres nombres sont connus (outils, question, contexte) ou petits (<= 20 : comptages comme '3 zones')."""
    known_text = json.dumps(tool_results, ensure_ascii=False) + " " + question + " " + json.dumps(ctx)
    allowed_dates = f"{question} {ctx.get('date')} {_next_day(ctx.get('date'))}"
    if not dates_are_known(answer, allowed_dates):
        return False
    answer = re.sub("[\u2010\u2011\u2012\u2013\u2212]", "-", answer)
    known = numbers(known_text)
    known_pct = {n for r in tool_results for n in numbers("".join(re.findall(r"\d+(?:[.,]\d+)?\s?%", json.dumps(r))))}
    for m in re.finditer(r"(\d+(?:[.,]\d+)?)\s?%", answer):
        if round(float(m.group(1).replace(",", ".")), 4) not in known_pct:
            return False
    stripped = ISO_DATE.sub("", FR_DATE.sub("", re.sub(r"\d+(?:[.,]\d+)?\s?%", "", answer)))
    return all(n in known or n <= 20 for n in numbers(stripped))


# --------------------------------------------------------------- mode sans LLM
def route(question, ctx):
    """Choisit un outil avec des mots-clés (sans LLM)."""
    q = question.casefold()
    if re.search(r"conseil|prévention|prevention|barbecue|mégot|megot|cigarette|agricol|champ|signal|que (dois|faire)", q):
        return "conseils_prevention", {"question": question}
    if re.search(r"fiab|confiance|précis|precis|niveau.*(sign|veut)|que vaut|marge|erreur", q):
        return "niveaux_fiabilite", {}
    m = re.search(r"z\d{3}_\d{3}", q)
    if m:
        return "risque_zone", {"zone_id": m.group().upper()}
    if re.search(r"bulletin|plus à risque|plus a risque|top|classement|zones", q):
        return "top_zones", {}
    if re.search(r"risque|risqu|feu|incendie|niveau|prévision|prevision|danger|probab|zone", q):
        return ("risque_zone", {}) if ctx.get("zone") else ("top_zones", {})
    return "hors_sujet", {}      # aucun mot-clé du domaine : on ne devine pas


def render(name, r):
    """Gabarit de réponse en français à partir du résultat d'un outil."""
    if "error" in r:
        return f"Je ne peux pas répondre : {r['error']}"
    if name == "risque_zone":
        txt = (f"Zone {r['zone']} : niveau « {r['niveau']} », risque estimé {r['risque']} pour le {r['jour_cible']} "
               f"(prévision faite le {r['prevision_faite_le']}).")
        return txt + " C'est un niveau relatif, pas une certitude."
    if name == "top_zones":
        lines = ", ".join(f"{z['zone']} ({z['niveau']}, {z['risque']})" for z in r["plus_a_risque"])
        c = r["zones_par_niveau"]
        return (f"Prévision du {r['prevision_faite_le']} pour le {r['jour_cible']}, {r['nb_zones_evaluees']} zones évaluées "
                f"({c['très élevé']} très élevé, {c['élevé']} élevé, {c['modéré']} modéré). Les plus à risque : {lines}.")
    if name == "niveaux_fiabilite":
        t = r["taux_de_feu_observe_par_niveau"]
        return (f"Sur les années de test, le taux moyen de feu le lendemain est de {r['taux_moyen_global']}. "
                f"Par niveau : faible {t['faible']}, modéré {t['modéré']}, élevé {t['élevé']}, très élevé {t['très élevé']}. "
                + r["note"])
    return "Conseils de prévention : " + " ".join(f"{c['conseil']} (source : {c['source']})" for c in r["conseils"])


OUT_OF_SCOPE = ("Je ne peux répondre qu'aux questions sur le risque d'incendie de végétation (zones à risque, niveau d'une zone, "
                "fiabilité des niveaux) et sur la prévention. Je n'ai pas d'outil pour répondre à cette question.")


def ask_without_llm(question, ctx, backend):
    name, args = route(question, ctx)
    if name == "hors_sujet":
        return {"answer": OUT_OF_SCOPE, "mode": "sans LLM (gabarit)", "tools": []}
    result = backend.call(name, args, ctx)
    return {"answer": render(name, result), "mode": "sans LLM (gabarit)", "tools": [(name, args, result)]}


# --------------------------------------------------------------- mode LLM
def ask(question, ctx, backend, use_llm=True):
    """ctx = {'date': 'AAAA-MM-JJ', 'zone': 'Z...'}. Renvoie {'answer', 'mode', 'tools', 'note'}."""
    if not use_llm:
        return ask_without_llm(question, ctx, backend)
    messages = [{"role": "system", "content": SYSTEM.format(date=ctx.get("date"), zone=ctx.get("zone") or "aucune")},
                {"role": "user", "content": question}]
    used = []
    try:
        for _ in range(MAX_ROUNDS + 1):
            msg = llm_groq.chat(messages, tools=TOOL_SPECS)
            calls = msg.get("tool_calls") or []
            if not calls:
                answer = re.sub(r"【[^】]*】", "", msg.get("content") or "").strip()   # marques de citation du modèle
                results = [r for _, _, r in used]
                if not used:
                    raise llm_groq.LLMUnavailable("le LLM a répondu sans consulter le modèle : réponse remplacée par un gabarit contrôlé")
                if not answer or not answer_is_grounded(answer, results, question, ctx):
                    raise llm_groq.LLMUnavailable("réponse rejetée : chiffres absents des résultats des outils")
                return {"answer": answer, "mode": "LLM (Groq) + outils", "tools": used, "note": None}
            messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls})
            for c in calls:
                name = c["function"]["name"]
                try:
                    args = json.loads(c["function"].get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                result = backend.call(name, args, ctx)
                used.append((name, args, result))
                messages.append({"role": "tool", "tool_call_id": c["id"], "content": json.dumps(result, ensure_ascii=False)})
        raise llm_groq.LLMUnavailable("trop d'appels d'outils")
    except llm_groq.LLMUnavailable as e:
        out = ask_without_llm(question, ctx, backend)
        out["note"] = f"Bascule sans LLM : {e}"
        return out


def check_llm():
    """Test de la clé Groq et de l'appel d'outils (une seule requête, quelques centaines de tokens)."""
    try:
        msg = llm_groq.chat([{"role": "user", "content": "Quels sont les conseils de prévention pour un barbecue ?"}],
                            tools=TOOL_SPECS, max_tokens=300)
    except llm_groq.LLMUnavailable as e:
        print("ÉCHEC :", e)
        return 1
    tools = [call["function"]["name"] for call in (msg.get("tool_calls") or [])]
    if "conseils_prevention" not in tools:
        print("ÉCHEC : l’outil conseils_prevention n’a pas été appelé. Outils demandés :", tools)
        return 1
    print("Clé et modèle OK. Outils demandés :", tools)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", nargs="?")
    ap.add_argument("--date", default="2025-07-02")
    ap.add_argument("--zone", default=None)
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--check-llm", action="store_true")
    ap.add_argument("--predictions", default="data/predictions.csv")
    args = ap.parse_args()
    if args.check_llm:
        sys.exit(check_llm())
    if not args.question:
        ap.error("donnez une question (ou --check-llm)")
    out = ask(args.question, {"date": args.date, "zone": args.zone}, Backend(args.predictions), use_llm=not args.no_llm)
    print(f"[{out['mode']}]")
    if out.get("note"):
        print("note :", out["note"])
    print(out["answer"])
    print("outils appelés :", [n for n, _, _ in out["tools"]])
