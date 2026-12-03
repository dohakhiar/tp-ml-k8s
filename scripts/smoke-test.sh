#!/usr/bin/env bash
# Test de fumee de l'API (utilise par la CI). Contrairement a test-api.sh, il ECHOUE (exit 1)
# des qu'une reponse n'est pas celle attendue -> la CI passe au rouge et la CD ne se lance pas.
#
# Usage : API_KEY=... ./scripts/smoke-test.sh [http://localhost:8000] [v1]
#   $1 : URL de base de l'API      (defaut http://localhost:8000)
#   $2 : MODEL_VERSION attendue    (defaut v1)
set -euo pipefail
BASE="${1:-http://localhost:8000}"
EXPECTED_MODEL="${2:-v1}"
KEY="${API_KEY:?API_KEY doit etre defini}"

fail() { echo "ECHEC : $*" >&2; exit 1; }
json() { python3 -c "import json,sys; d=json.load(sys.stdin); print($1)"; }

echo "== attente de /ready (modeles charges + Redis joignable)"
for i in $(seq 1 30); do
  if curl -fsS "$BASE/ready" >/dev/null 2>&1; then echo "pret apres $i essai(s)"; break; fi
  [ "$i" -eq 30 ] && { curl -sS "$BASE/ready" || true; echo; fail "/ready ne repond pas 200"; }
  sleep 2
done

echo "== /api/info"
INFO=$(curl -fsS "$BASE/api/info")
echo "$INFO"
[ "$(echo "$INFO" | json 'd["models_loaded"]')" = "True" ] || fail "models_loaded n'est pas true"
[ "$(echo "$INFO" | json 'd["model_version"]')" = "$EXPECTED_MODEL" ] || fail "model_version attendue : $EXPECTED_MODEL"

EX=$(curl -fsS "$BASE/api/examples")

for case in "malin:maligne" "benin:benigne"; do
  ex="${case%%:*}"; expected="${case##*:}"
  echo "== classification ($ex) -> attendu : $expected"
  BODY=$(echo "$EX" | json "json.dumps({'features': d['$ex']})")
  OUT=$(curl -fsS -X POST -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
        -d "$BODY" "$BASE/api/predict/classification")
  echo "$OUT"
  [ "$(echo "$OUT" | json 'd["prediction"]')" = "$expected" ] || fail "classification $ex incorrecte"
done

echo "== regression (malin, sans 'mean area')"
BODY=$(echo "$EX" | json "json.dumps({'features': {k: v for k, v in d['malin'].items() if k != 'mean area'}})")
OUT=$(curl -fsS -X POST -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
      -d "$BODY" "$BASE/api/predict/regression")
echo "$OUT"
echo "$OUT" | python3 -c "import json,sys; p=json.load(sys.stdin)['prediction']; sys.exit(0 if isinstance(p,(int,float)) and p > 0 else 1)" \
  || fail "la regression ne renvoie pas une surface positive"

echo "== securite : une prediction SANS cle doit etre refusee (401)"
BODY=$(echo "$EX" | json "json.dumps({'features': d['malin']})")
CODE=$(curl -s -o /dev/null -w '%{http_code}' -X POST -H "Content-Type: application/json" \
       -d "$BODY" "$BASE/api/predict/classification")
[ "$CODE" = "401" ] || fail "attendu 401 sans cle, obtenu $CODE"

echo "== /api/stats (compteurs Redis)"
curl -fsS "$BASE/api/stats"; echo
echo "TEST DE FUMEE OK"
