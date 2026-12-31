#!/usr/bin/env bash
# Uji cepat setelah "docker compose up --build --wait": API menebak benar ketiga contoh,
# UI hidup, dan container UI bisa menghubungi API lewat API_URL.
set -euo pipefail
cd "$(dirname "$0")/.."

api="http://localhost:${API_PORT:-8000}"
ui="http://localhost:${UI_PORT:-8501}"

curl -fsS "$api/health" > /dev/null
echo "OK  API sehat"

for label in rock paper scissors; do
    result=$(curl -fsS -F "file=@images/$label.png" "$api/predict")
    if ! grep -Eq "\"label\": ?\"$label\"" <<< "$result"; then
        echo "GAGAL  images/$label.png: $result" >&2
        exit 1
    fi
    echo "OK  $label  $result"
done

curl -fsS "$ui/_stcore/health" > /dev/null
echo "OK  UI sehat"

docker compose exec -T ui python -c \
    "import os, urllib.request; urllib.request.urlopen(os.environ['API_URL'] + '/health', timeout=10)"
echo "OK  UI terhubung ke API"
