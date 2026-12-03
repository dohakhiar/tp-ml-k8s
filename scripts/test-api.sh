#!/usr/bin/env bash
# Usage : ./scripts/test-api.sh http://localhost:8000   (ou http://bc.local)
# Necessite curl et python3 (pour fabriquer le JSON).
set -euo pipefail
BASE="${1:-http://localhost:8000}"
# cle : variable API_KEY, sinon lue dans le Secret api-secret du cluster
KEY="${API_KEY:-$(kubectl get secret api-secret -o jsonpath='{.data.API_KEY}' | base64 -d)}"
echo "== /health";   curl -s "$BASE/health"; echo
echo "== /api/info"; curl -s "$BASE/api/info"; echo
EX=$(curl -s "$BASE/api/examples")
for k in malin benin; do
  echo "== classification ($k)"
  BODY=$(python3 -c "import json,sys; e=json.loads(sys.argv[1]); print(json.dumps({'features': e['$k']}))" "$EX")
  curl -s -X POST -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
       -d "$BODY" "$BASE/api/predict/classification"; echo
done
echo "== regression (malin)"
BODY=$(python3 -c "import json,sys; e=json.loads(sys.argv[1])['malin']; e.pop('mean area'); print(json.dumps({'features': e}))" "$EX")
curl -s -X POST -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
     -d "$BODY" "$BASE/api/predict/regression"; echo
echo "== /api/stats"; curl -s "$BASE/api/stats"; echo
