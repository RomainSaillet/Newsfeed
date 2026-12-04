#!/usr/bin/env python3
"""Publie la veille Content / Production / Social sur le site (output/veille/).

Usage : python3 tools/publier_veille.py [DOSSIER_SOURCE]
DOSSIER_SOURCE contient index.html (page de l'artifact) et editions.json.
Par défaut : /mnt/project-files/veille

Le site est réservé aux équipes : la page et ses éditions sont réunies dans
un seul fichier, puis chiffrées avec le mot de passe du site (variable
SITE_PASSWORD, sinon /mnt/project-files/site/mot-de-passe.txt).
Rien n'est écrit en clair dans le dépôt, qui est public.
"""
import json, os, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
src = Path(sys.argv[1] if len(sys.argv) > 1 else "/mnt/project-files/veille")
dst = ROOT / "output" / "veille"
dst.mkdir(parents=True, exist_ok=True)

pw = os.environ.get("SITE_PASSWORD") or Path("/mnt/project-files/site/mot-de-passe.txt").read_text().strip()
if not pw:
    sys.exit("Mot de passe du site introuvable : rien n'est publié")

eds = json.loads((src / "editions.json").read_text(encoding="utf-8"))
page = (src / "index.html").read_text(encoding="utf-8")

# 1. Document HTML complet
if "<body" not in page:
    head, sep, body = page.partition('<div class="band">')
    if not sep:
        sys.exit('Structure de page inattendue : <div class="band"> introuvable')
    for tag in ('<meta name="claude:viewport-fit-sides" content="cover">\n', '<meta charset="utf-8">\n'):
        head = head.replace(tag, "")
    page = ('<!doctype html>\n<html lang="fr">\n<head>\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
            '<meta name="robots" content="noindex">\n'
            + head + "</head>\n<body>\n" + sep + body + "\n</body>\n</html>\n")

# 2. Lien vers le flux quotidien
nav = '<a class="src" href="../" style="margin-right:6px;white-space:nowrap">← Flux</a>'
if nav not in page:
    page = page.replace('<div class="ctl">', '<div class="ctl">\n      ' + nav, 1)

# 3. Éditions intégrées à la page (pas de editions.json en clair sur le site)
fetch = "fetch('editions.json').then(r=>r.json())"
if fetch not in page:
    sys.exit("Chargement des éditions introuvable dans la page")
data = json.dumps(eds, ensure_ascii=False).replace("</", "<\\/")
page = page.replace(fetch, "Promise.resolve(window.__EDITIONS__)", 1)
page = page.replace("</head>", f"<script>window.__EDITIONS__={data};</script>\n</head>", 1)

# 4. Chiffrement
out = dst / "index.html"
out.write_text(page, encoding="utf-8")
(dst / "editions.json").unlink(missing_ok=True)
subprocess.run([str(ROOT / "tools" / "chiffrer.sh"), str(out)], check=True,
               env={**os.environ, "SITE_PASSWORD": pw})
print(f"Veille publiée et chiffrée dans {dst} ({len(eds)} édition(s))")
