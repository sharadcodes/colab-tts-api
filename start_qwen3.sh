#!/usr/bin/env bash
# start_qwen3.sh — launch the Qwen3-TTS API.
#
# Creates an isolated uv venv at venv/qwen3, installs torch + qwen-tts, starts a
# Cloudflare quick tunnel + the FastAPI server, and prints the URL.
# Model weights download from Hugging Face on first load.
# 1.7B needs ~8GB VRAM — fits a Colab free T4; use 0.6B (~4GB) if tight.
#
# Usage:
#   ./start_qwen3.sh
#   QWEN3_MODE=custom QWEN3_SPEAKER=Ryan QWEN3_LANGUAGE=English ./start_qwen3.sh
#
# Env vars (all optional):
#   QWEN3_SIZE          : 1.7B | 0.6B                     (default: 1.7B)
#   QWEN3_MODE          : clone | design | custom         (default: clone)
#   QWEN3_SPEAKER       : preset voice name               (custom, default: Vivian)
#   QWEN3_LANGUAGE      : e.g. English | Chinese          (custom, default: English)
#   QWEN3_INSTRUCT      : style/emotion instruction       (design/custom, default: "")
#   PORT                : int                             (default: 8000)
#   HOST                : str                             (default: 0.0.0.0)
#   VENV_DIR            : path                            (default: ./venv/qwen3)
#   CUDA_TAG            : cu118 | cu124 | cu126           (default: cu124)
#
set -euo pipefail
MODEL="qwen3"
QWEN3_SIZE="${QWEN3_SIZE:-1.7B}"
QWEN3_MODE="${QWEN3_MODE:-clone}"
QWEN3_SPEAKER="${QWEN3_SPEAKER:-Vivian}"
QWEN3_LANGUAGE="${QWEN3_LANGUAGE:-English}"
QWEN3_INSTRUCT="${QWEN3_INSTRUCT:-}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
. "$HERE/common.sh"

banner
gpu_check
ensure_uv
ensure_venv
install_common

# ─── Qwen3-TTS deps ───────────────────────────
echo "Installing Qwen3-TTS..."
uv_install "torch" "torchaudio" "--index-url" "$TORCH_INDEX"
uv_install "qwen-tts" "librosa"

verify_imports
ensure_cloudflared
start_tunnel
print_endpoints

export QWEN3_SIZE="$QWEN3_SIZE"
export QWEN3_MODE="$QWEN3_MODE"
export QWEN3_SPEAKER="$QWEN3_SPEAKER"
export QWEN3_LANGUAGE="$QWEN3_LANGUAGE"
export QWEN3_INSTRUCT="$QWEN3_INSTRUCT"
run_server
