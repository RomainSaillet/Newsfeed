#!/usr/bin/env bash
# Chiffre des pages HTML avec le mot de passe du site (StatiCrypt, AES-256).
# Usage : SITE_PASSWORD=... tools/chiffrer.sh FICHIER_HTML [FICHIER_HTML...]
# Chaque fichier est remplacé sur place par sa version protégée.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${SITE_PASSWORD:?SITE_PASSWORD manquant : on ne publie rien en clair}"
for f in "$@"; do
  STATICRYPT_PASSWORD="$SITE_PASSWORD" npx --yes staticrypt@3.5.4 "$f" \
    --config .staticrypt.json --directory "$(dirname "$f")" --remember 30 --short \
    --template-title "Mantu News" \
    --template-instructions "Site réservé aux équipes Mantu. Entrez le mot de passe communiqué en interne." \
    --template-placeholder "Mot de passe" \
    --template-button "Entrer" \
    --template-remember "Se souvenir de moi (30 jours)" \
    --template-error "Mot de passe incorrect" \
    --template-toggle-show "Afficher le mot de passe" \
    --template-toggle-hide "Masquer le mot de passe" \
    --template-color-primary "#0071e3" \
    --template-color-secondary "#f5f5f7" >/dev/null
  grep -q staticrypt "$f" || { echo "Échec du chiffrement de $f" >&2; exit 1; }
  echo "Chiffré : $f"
done
