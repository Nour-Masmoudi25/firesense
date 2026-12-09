"""Appel du LLM (Groq, offre gratuite) : une seule fonction, `chat`.

Groq parle le même "langage" que l'API OpenAI (URL .../openai/v1/chat/completions).
Pour changer de fournisseur plus tard (Bedrock, autre API), on ne change que ce fichier.

Réglages (variables d'environnement ou fichier .env, JAMAIS dans GitHub) :
  GROQ_API_KEY          obligatoire
  GROQ_MODEL            défaut : openai/gpt-oss-120b
  GROQ_REASONING_EFFORT optionnel (low / medium / high) : à définir seulement si le modèle l'accepte
"""
import os
from pathlib import Path

URL = "https://api.groq.com/openai/v1/chat/completions"


class LLMUnavailable(Exception):
    """Pas de clé, limite atteinte, réseau coupé... : l'agent bascule en mode sans LLM."""


def load_env(path=".env"):
    """Lit .env (lignes CLE=valeur) sans écraser les variables déjà définies."""
    p = Path(path)
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def get_api_key():
    """Charge la clé locale si elle a été renseignée."""
    load_env()
    key = os.getenv("GROQ_API_KEY", "").strip()
    if key and key != "votre_cle_ici":
        return key
    return None


def chat(messages, tools=None, timeout=30, max_tokens=800):
    """Envoie la conversation, renvoie le message de réponse (dict avec 'content' et/ou 'tool_calls')."""
    key = get_api_key()
    if not key:
        raise LLMUnavailable("GROQ_API_KEY absente (mettez-la dans .env)")
    import requests   # importé ici : le mode sans LLM n'en a pas besoin

    body = {"model": os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), "messages": messages,
            "temperature": 0, "max_tokens": max_tokens}
    if os.getenv("GROQ_REASONING_EFFORT"):
        body["reasoning_effort"] = os.environ["GROQ_REASONING_EFFORT"]
    if tools:
        body["tools"], body["tool_choice"] = tools, "auto"
    try:
        r = requests.post(URL, json=body, headers={"Authorization": f"Bearer {key}"}, timeout=timeout)
    except requests.RequestException as e:
        raise LLMUnavailable(f"réseau : {type(e).__name__}") from e
    if r.status_code == 429:
        raise LLMUnavailable("limite Groq atteinte (429) : réessayez plus tard")
    if r.status_code != 200:
        try:
            detail = r.json()["error"]["message"]
        except (KeyError, ValueError):
            detail = r.text
        raise LLMUnavailable(f"Groq a répondu {r.status_code} : {detail[:160]}")
    try:
        return r.json()["choices"][0]["message"]
    except (KeyError, IndexError, ValueError) as e:
        raise LLMUnavailable("réponse Groq inattendue") from e
