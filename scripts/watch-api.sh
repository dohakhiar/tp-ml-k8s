#!/usr/bin/env bash
URL="${1:-http://bc.local/api/info}"
while true; do
  R=$(curl -s -m 2 -f "$URL") \
    && echo "$(date +%T.%3N) $(echo "$R" | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["app_version"], d["model_version"], d["pod"])')" \
    || echo "$(date +%T.%3N) ERREUR"
  sleep 0.5
done
