#!/usr/bin/env python3
"""Publie la veille Content / Production / Social sur le site (output/veille/).

Usage : python tools/publier_veille.py [DOSSIER_SOURCE]
DOSSIER_SOURCE contient index.html (page de l'artifact) et editions.json.
Par défaut : /mnt/project-files/veille
La page de l'artifact est un fragment HTML : on l'enveloppe dans un document
complet et on ajoute un lien vers le flux quotidien.
"""
import json, sys
from pathlib import Path

src = Path(sys.argv[1] if len(sys.argv) > 1 else "/mnt/project-files/veille")
dst = Path(__file__).resolve().parent.parent / "output" / "veille"
dst.mkdir(parents=True, exist_ok=True)

eds = json.loads((src / "editions.json").read_text(encoding="utf-8"))  # valide le JSON
(dst / "editions.json").write_text(json.dumps(eds, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

page = (src / "index.html").read_text(encoding="utf-8")
if "<body" not in page:
    head, sep, body = page.partition('<div class="band">')
    if not sep:
        sys.exit("Structure de page inattendue : <div class=\"band\"> introuvable")
    for tag in ('<meta name="claude:viewport-fit-sides" content="cover">\n', '<meta charset="utf-8">\n'):
        head = head.replace(tag, "")
    page = ('<!doctype html>\n<html lang="fr">\n<head>\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
            '<meta name="description" content="Veille éditoriale Content, Production et Social media.">\n'
            + head + "</head>\n<body>\n" + sep + body + "\n</body>\n</html>\n")
nav = '<a class="src" href="../" style="margin-right:6px">← Flux quotidien</a>'
if nav not in page:
    page = page.replace('<div class="ctl">', '<div class="ctl">\n      ' + nav, 1)
(dst / "index.html").write_text(page, encoding="utf-8")
print(f"Veille publiée dans {dst} ({len(eds)} édition(s))")
