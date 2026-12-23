#!/bin/bash
# Compare 0.6.1 with this checkout on a local model: run.sh MODEL.gguf [RESULTS]
# Needs llama-server (or LLAMA_SERVER=/path/to/it) and Python 3.11 or later (or PYTHON=...). It starts its own server on
# port 18080 (or PORT=...), stops only that one, and keeps the two versions in a temporary folder. Stopped and run again,
# it goes on from the results it has.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
model=$1; out=${2:-$here/results}; port=${PORT:-18080}; server=${LLAMA_SERVER:-llama-server}; python=${PYTHON:-python3}
url=http://127.0.0.1:$port
if curl -s "$url/health" >/dev/null 2>&1; then echo "port $port is taken: set PORT" >&2; exit 1; fi
work=$(mktemp -d); mkdir -p "$out"; pid=
trap '[ -z "$pid" ] || kill "$pid" 2>/dev/null; rm -rf "$work"' EXIT
"$python" -m venv "$work/old"; "$work/old/bin/pip" install -q gramscii-semantic-chapters==0.6.1
"$python" -m venv "$work/new"; "$work/new/bin/pip" install -q "$here/../.."
"$server" -m "$model" --host 127.0.0.1 --port "$port" -c 32768 --parallel 4 --jinja --reasoning off -ngl 99 \
  > "$out/server.log" 2>&1 & pid=$!
for _ in $(seq 120); do curl -sf "$url/health" >/dev/null 2>&1 && break; kill -0 "$pid"; sleep 1; done
curl -sf "$url/health" >/dev/null
cd "$work"
"$work/new/bin/python" "$here/compare.py" verify --label 0.7 --out "$out" --url "$url"
"$work/new/bin/python" "$here/compare.py" repair --label 0.7 --out "$out" --url "$url"
"$work/new/bin/python" "$here/compare.py" build --label 0.7 --out "$out" --url "$url"
"$work/old/bin/python" "$here/compare.py" build --label 0.6.1 --out "$out" --url "$url"
"$work/new/bin/python" "$here/compare.py" report --out "$out" | tee "$out/report.txt"
