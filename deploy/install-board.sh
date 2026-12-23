#!/usr/bin/env bash
set -euo pipefail

APP_DIR="${APP_DIR:-/opt/ax-voice-assistant}"
UVICORN_BIN="${UVICORN_BIN:-${APP_DIR}/.venv/bin/uvicorn}"
LLM_MODEL_DIR="${LLM_MODEL_DIR:-/opt/models/Qwen3.6-35B-A3B-AX8860-llama.cpp}"
TTS_MODEL_DIR="${TTS_MODEL_DIR:-/opt/models/VoxCPM2-AX8860-llama.cpp}"
PUBLIC_IP="${AX_PUBLIC_IP:-$(hostname -I | awk '{print $1}')}"

mkdir -p "$APP_DIR/certs"
if [ ! -f "$APP_DIR/certs/cert.pem" ] || [ ! -f "$APP_DIR/certs/key.pem" ]; then
  openssl req -x509 -newkey rsa:2048 -nodes \
    -keyout "$APP_DIR/certs/key.pem" -out "$APP_DIR/certs/cert.pem" -days 365 \
    -subj "/CN=ax-voice-assistant" \
    -addext "subjectAltName=IP:${PUBLIC_IP},DNS:localhost"
fi

render_unit() {
  local src="$1" dst="$2"
  sed \
    -e "s|/opt/ax-voice-assistant/.venv/bin/uvicorn|${UVICORN_BIN}|g" \
    -e "s|/opt/ax-voice-assistant|${APP_DIR}|g" \
    -e "s|/opt/models/Qwen3.6-35B-A3B-AX8860-llama.cpp|${LLM_MODEL_DIR}|g" \
    -e "s|/opt/models/VoxCPM2-AX8860-llama.cpp|${TTS_MODEL_DIR}|g" \
    "$src" > "$dst"
}

render_unit "$APP_DIR/deploy/ax-voice-llm.service" /etc/systemd/system/ax-voice-llm.service
render_unit "$APP_DIR/deploy/ax-voice-tts.service" /etc/systemd/system/ax-voice-tts.service
render_unit "$APP_DIR/deploy/ax-voice-assistant.service" /etc/systemd/system/ax-voice-assistant.service
render_unit "$APP_DIR/deploy/ax-voice-assistant-https.service" /etc/systemd/system/ax-voice-assistant-https.service

systemctl daemon-reload
systemctl enable ax-voice-llm.service ax-voice-tts.service ax-voice-assistant.service ax-voice-assistant-https.service
if systemctl list-unit-files qwen3-asr.service >/dev/null 2>&1; then
  systemctl enable qwen3-asr.service
  systemctl restart qwen3-asr.service
fi
systemctl restart ax-voice-llm.service ax-voice-tts.service
systemctl restart ax-voice-assistant.service ax-voice-assistant-https.service

echo "Installed AX Voice Assistant:"
echo "  HTTP : http://${PUBLIC_IP}:8098/"
echo "  HTTPS: https://${PUBLIC_IP}:8099/  (use HTTPS for LAN browser microphone)"
