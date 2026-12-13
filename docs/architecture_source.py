"""Source du schéma docs/architecture.svg (SVG écrit à la main). Lancer : python docs/architecture_source.py puis ouvrir architecture.svg."""
from xml.sax.saxutils import escape

W, H = 1700, 1010
out = []
STYLE = {
    "local": ("#d8f0dc", "#2e7d32", ""),
    "aws": ("#ffe5c2", "#e08a00", ""),
    "tmp": ("#ffe5c2", "#c0392b", 'stroke-dasharray="7 4"'),
    "plan": ("#efefef", "#888888", 'stroke-dasharray="5 4"'),
}


def box(x, y, w, h, title, sub="", kind="aws"):
    fill, stroke, dash = STYLE[kind]
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="2" {dash}/>')
    colour = "#555" if kind == "plan" else "#111"
    lines = sub.split("\n") if sub else []
    size = min(15, (w - 14) / (0.62 * len(title)))
    ty = y + h / 2 - (8 * len(lines) if lines else -5)
    out.append(f'<text x="{x + w/2}" y="{ty}" text-anchor="middle" font-size="{size:.1f}" font-weight="700" fill="{colour}">{escape(title)}</text>')
    for i, line in enumerate(lines):
        small = min(12.5, (w - 14) / (0.58 * len(line)))
        out.append(f'<text x="{x + w/2}" y="{ty + 18 + 16*i}" text-anchor="middle" font-size="{small:.1f}" fill="{colour}">{escape(line)}</text>')


def lane(y, h, title):
    out.append(f'<rect x="20" y="{y}" width="{W-40}" height="{h}" rx="10" fill="#fafafa" stroke="#bbb"/>')
    out.append(f'<text x="36" y="{y+24}" font-size="15" font-weight="700" fill="#444">{escape(title)}</text>')


def arrow(x1, y1, x2, y2, label="", dashed=False):
    dash = 'stroke-dasharray="6 4"' if dashed else ""
    out.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#333" stroke-width="2" {dash} marker-end="url(#a)"/>')
    if label:
        out.append(f'<text x="{(x1+x2)/2}" y="{(y1+y2)/2 - 6}" text-anchor="middle" font-size="12" fill="#333">{escape(label)}</text>')


def path(points, label="", lx=0, ly=0, dashed=False):
    dash = 'stroke-dasharray="6 4"' if dashed else ""
    pts = " ".join(f"{x},{y}" for x, y in points)
    out.append(f'<polyline points="{pts}" fill="none" stroke="#333" stroke-width="2" {dash} marker-end="url(#a)"/>')
    if label:
        out.append(f'<text x="{lx}" y="{ly}" text-anchor="middle" font-size="12" fill="#333">{escape(label)}</text>')


out.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="DejaVu Sans, Arial, sans-serif">')
out.append('<defs><marker id="a" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto"><path d="M0,0 L10,4 L0,8 z" fill="#333"/></marker></defs>')
out.append(f'<rect width="{W}" height="{H}" fill="white"/>')
out.append('<text x="850" y="32" text-anchor="middle" font-size="22" font-weight="700">FireSense Tunisie : architecture AWS (Learner Lab, us-east-1)</text>')

# Légende
lx = 40
for kind, label in (("local", "en local"), ("aws", "AWS réalisé et vérifié"), ("tmp", "AWS réalisé, temporaire (supprimé après usage)"),
                    ("plan", "conçu, non réalisé")):
    fill, stroke, dash = STYLE[kind]
    out.append(f'<rect x="{lx}" y="48" width="26" height="16" rx="3" fill="{fill}" stroke="{stroke}" stroke-width="2" {dash}/>')
    out.append(f'<text x="{lx+34}" y="61" font-size="13">{escape(label)}</text>')
    lx += 60 + 7.2 * len(label)

# 1. Données
lane(80, 200, "1. Données : ingestion, nettoyage, stockage, analyse")
box(50, 125, 190, 62, "FIRMS + Open-Meteo", "feux (VIIRS) et météo (ERA5)", "local")
box(50, 205, 190, 56, "Redpanda (Kafka) local", "+ consommateur ETL", "local")
box(320, 125, 170, 62, "Kinesis", "flux, 1 shard", "tmp")
box(550, 125, 170, 62, "Lambda ETL", "nettoyage des lignes", "aws")
box(780, 125, 150, 62, "S3 raw", "données brutes", "aws")
box(990, 125, 190, 62, "S3 clean", "dataset, modèles, jours servis", "aws")
box(1250, 125, 190, 62, "Glue + Athena", "requêtes SQL, 2 tables", "aws")
arrow(240, 156, 320, 156)
arrow(490, 156, 550, 156)
arrow(720, 156, 780, 156)
arrow(930, 156, 990, 156)
arrow(1180, 156, 1250, 156)
path([(240, 233), (1040, 233), (1040, 187)], "nettoyage en local (Redpanda), dataset envoyé dans S3", 640, 225, True)
out.append('<text x="1450" y="150" font-size="12.5" fill="#333">31 jours réels rejoués</text><text x="1450" y="167" font-size="12.5" fill="#333">(août 2024) : 9 094 → 8 454</text>')

# 2. Apprentissage
lane(300, 150, "2. Apprentissage (SageMaker, ml.m5.large)")
box(320, 340, 230, 62, "Job d'entraînement", "régression logistique, 26 variables", "aws")
box(620, 340, 230, 62, "Réglage bayésien", "20 essais : gain en validation, pas en test", "aws")
box(920, 340, 260, 62, "Endpoint + test de charge", "451 requêtes, 0 erreur, p50 50 ms", "tmp")
path([(1130, 187), (1130, 322), (435, 322), (435, 340)], "lit train/dataset.csv.gz", 800, 316)
arrow(550, 371, 620, 371, "", True)

# 3. Orchestration
lane(470, 170, "3. Orchestration (Step Functions)")
box(50, 515, 170, 62, "EventBridge", "chaque semaine (désactivé)", "aws")
box(290, 515, 300, 70, "Pipeline firesense-pipeline", "données → entraînement → évaluation\n→ portail de qualité → publication", "aws")
box(660, 515, 190, 62, "Lambda évaluation", "AUC-PR de validation ≥ 0,15", "aws")
box(920, 515, 210, 62, "S3 : copie versionnée", "models/pipeline/<job>/", "aws")
box(1200, 515, 170, 62, "SNS", "e-mail publié / refusé / échec", "aws")
arrow(220, 546, 290, 546)
arrow(590, 546, 660, 546)
arrow(850, 546, 920, 546)
out.append('<text x="885" y="536" text-anchor="middle" font-size="11" fill="#333">si accepté</text>')
arrow(1130, 546, 1200, 546)
arrow(440, 515, 440, 402)
out.append('<text x="452" y="462" font-size="12" fill="#333">lance le job</text>')

# 4. Service
lane(660, 170, "4. Service et interface")
box(320, 705, 260, 62, "API Gateway + Lambda", "jeton, 5 req/s, jours servis depuis S3", "aws")
box(680, 705, 270, 62, "EC2 t3.small : dashboard", "Streamlit : carte, replay, vue Kinesis", "tmp")
box(1050, 705, 300, 62, "Agent LLM (Groq)", "4 outils en lecture seule, ne prédit pas", "local")
arrow(950, 736, 1050, 736, "appelle")

# 5. Exploitation
lane(850, 70, "")
out.append('<text x="36" y="874" font-size="15" font-weight="700" fill="#444">5. Exploitation</text>')
box(60, 880, 420, 32, "CloudFormation : 4 piles (mlops, api, gardien, pipeline)", "", "aws")
box(510, 880, 300, 32, "CloudWatch : alarme + métriques", "", "aws")
box(840, 880, 340, 32, "Lambda gardien : supprime ce qui traîne", "", "aws")
box(1210, 880, 330, 32, "Plafonds : endpoint et flux 2 h, EC2 4 h", "", "aws")

# Conçu, non réalisé
lane(930, 70, "")
out.append('<text x="36" y="954" font-size="15" font-weight="700" fill="#444">Conçu, non réalisé</text>')
box(220, 960, 200, 32, "Amazon MSK (refusé)", "", "plan")
box(450, 960, 200, 32, "Bedrock (refusé)", "", "plan")
box(680, 960, 280, 32, "SageMaker Pipelines + Registry", "", "plan")
out.append('<text x="1010" y="981" font-size="12.5" fill="#555">remplacés par Redpanda, Groq, Step Functions</text>')
out.append('</svg>')
open("architecture.svg", "w", encoding="utf-8").write("\n".join(out))
