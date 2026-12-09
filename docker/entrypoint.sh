#!/usr/bin/env bash
set -euo pipefail

if [ ! -f "${MODEL_PATH}" ]; then
  if [ "${ALLOW_BASE_MODEL:-0}" = "1" ] && [ -f "${BASE_MODEL_PATH:-}" ]; then
    echo "Development mode: using base GGUF at ${BASE_MODEL_PATH}" >&2
    MODEL_PATH="${BASE_MODEL_PATH}"
  else
    echo "Model required at ${MODEL_PATH}. ALLOW_BASE_MODEL=1 enables the baseline for development." >&2
    exit 1
  fi
fi

LLAMA_BIN="${LLAMA_BIN:-/app/llama-server}"
command -v "${LLAMA_BIN}" >/dev/null 2>&1 || LLAMA_BIN="$(command -v llama-server)"

"${LLAMA_BIN}" -m "${MODEL_PATH}" --host 127.0.0.1 --port 8081 \
  -ngl 0 -t "${LLAMA_THREADS}" -c 4096 -np 1 --log-disable &
llama_pid=$!
deadline=$((SECONDS + 55))

while (( SECONDS < deadline )); do
  if ! kill -0 "${llama_pid}" 2>/dev/null; then
    echo "llama-server exited before readiness" >&2
    exit 1
  fi
  if curl --noproxy '*' --max-time 1 -sf http://127.0.0.1:8081/health >/dev/null; then
    exec python3 -m uvicorn app.server:app --host 0.0.0.0 --port 8000
  fi
  sleep 0.25
done

echo "llama-server did not become ready before the startup deadline" >&2
kill "${llama_pid}" 2>/dev/null || true
exit 1
