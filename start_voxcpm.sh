#!/usr/bin/env bash
# start_voxcpm.sh — launch the VoxCPM2 TTS API.
#
# Creates an isolated uv venv at venv/voxcpm, installs torch + voxcpm, starts a
# Cloudflare quick tunnel + the FastAPI server, and prints the URL.
# Model weights download from Hugging Face on first load.
#
# Usage:
#   ./start_voxcpm.sh
#   VOXCPM_CFG_VALUE=2.0 VOXCPM_TIMESTEPS=10 ./start_voxcpm.sh
#
# Env vars (all optional):
#   VOXCPM_CFG_VALUE    : float                           (default: 2.0)
#   VOXCPM_TIMESTEPS    : int                             (default: 10)
#   VOXCPM_SEED         : int                             (default: 42)
#   PORT                : int                             (default: 8000)
#   HOST                : str                             (default: 0.0.0.0)
#   VENV_DIR            : path                            (default: ./venv/voxcpm)
#   CUDA_TAG            : cu118 | cu124 | cu126           (default: cu124)
#
set -euo pipefail
MODEL="voxcpm"
VOXCPM_CFG_VALUE="${VOXCPM_CFG_VALUE:-2.0}"
VOXCPM_TIMESTEPS="${VOXCPM_TIMESTEPS:-10}"
VOXCPM_SEED="${VOXCPM_SEED:-42}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
. "$HERE/common.sh"

banner
gpu_check
ensure_uv
ensure_venv
install_common

# ─── VoxCPM deps ──────────────────────────────
echo "Installing VoxCPM2..."
uv_install "torch" "torchaudio" "--index-url" "$TORCH_INDEX"
uv_install "voxcpm"

verify_imports
ensure_cloudflared
start_tunnel
print_endpoints

export VOXCPM_CFG_VALUE="$VOXCPM_CFG_VALUE"
export VOXCPM_TIMESTEPS="$VOXCPM_TIMESTEPS"
export VOXCPM_SEED="$VOXCPM_SEED"
run_server
