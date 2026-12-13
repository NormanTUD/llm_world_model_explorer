#!/usr/bin/env bash
# Enable the optional PyTorch GPU backend for worldllm.
#
# It recreates .venv-worldllm with Python 3.12 (PyTorch has no wheels for 3.14),
# installs the base dependencies and a CUDA-enabled PyTorch wheel, then verifies
# that torch can actually see and use the GPU.
#
# Usage:
#   ./enable_gpu.sh
#   WORLDLLM_TORCH_INDEX=https://download.pytorch.org/whl/cu128 ./enable_gpu.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

VENV_DIR="$SCRIPT_DIR/.venv-worldllm"
PY="$VENV_DIR/bin/python"
MARKER="$VENV_DIR/.gpu_torch_install_failed"

say() { printf '\n\033[1;36m[enable_gpu]\033[0m %s\n' "$*"; }
warn() { printf '\n\033[1;33m[enable_gpu]\033[0m %s\n' "$*" >&2; }
fail() { printf '\n\033[1;31m[enable_gpu]\033[0m %s\n' "$*" >&2; exit 1; }

command -v nvidia-smi >/dev/null 2>&1 || fail "nvidia-smi not found. This script needs an NVIDIA GPU."
command -v uv >/dev/null 2>&1 || fail "uv is not installed. Install it first: https://docs.astral.sh/uv/"

say "Detected GPU:"
nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.free --format=csv,noheader || true

say "Recreating $VENV_DIR with Python 3.12 (PyTorch-compatible) ..."
uv venv --python 3.12 --clear "$VENV_DIR"
rm -f "$MARKER"

say "Installing base dependencies ..."
uv pip install --python "$PY" autograd rich 'plotext==5.3.2' numpy

indexes=()
if [[ -n "${WORLDLLM_TORCH_INDEX:-}" ]]; then
    indexes+=("$WORLDLLM_TORCH_INDEX")
fi
indexes+=(
    "https://download.pytorch.org/whl/cu128"
    "https://download.pytorch.org/whl/cu126"
    "https://download.pytorch.org/whl/cu124"
)

installed_with_cuda=false
for index in "${indexes[@]}"; do
    say "Trying PyTorch CUDA wheels from: $index"
    if uv pip install --python "$PY" torch --index-url "$index" --force-reinstall; then
        if "$PY" - <<'PY' >/dev/null 2>&1
import torch
raise SystemExit(0 if torch.cuda.is_available() else 1)
PY
        then
            installed_with_cuda=true
            break
        fi
        warn "Torch installed from $index, but CUDA is not available with that wheel."
    else
        warn "No compatible torch wheel at $index."
    fi
done

if [[ "$installed_with_cuda" != "true" ]]; then
    warn "CUDA wheels did not work. Trying the default PyPI torch wheel as a last resort ..."
    if uv pip install --python "$PY" torch --force-reinstall; then
        if "$PY" - <<'PY'
import torch
raise SystemExit(0 if torch.cuda.is_available() else 1)
PY
        then
            installed_with_cuda=true
        fi
    fi
fi

if [[ "$installed_with_cuda" != "true" ]]; then
    touch "$MARKER"
    "$PY" - <<'PY' || true
import torch
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
print("nvidia-smi sees a GPU, but torch does not. The installed wheel is probably CPU-only or the driver/CUDA combination is incompatible.")
PY
    fail "GPU backend could not be enabled. Try a different WORLDLLM_TORCH_INDEX (e.g. cu128, cu126, cu124) or update the NVIDIA driver."
fi

rm -f "$MARKER"

say "GPU smoke test:"
"$PY" - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
print("device count:", torch.cuda.device_count())
print("device:", torch.cuda.get_device_name(0))
free, total = torch.cuda.mem_get_info()
print(f"vram: {free / 1024**3:.1f} GB free / {total / 1024**3:.1f} GB")
a = torch.randn(64, 64, device="cuda")
b = a @ a
torch.cuda.synchronize()
print("cuda matmul: OK", b.device)
PY

say "Running worldllm doctor ..."
"$PY" worldllm.py doctor || true

say "Done. GPU backend is enabled."
say "Start training with:  ./start_test_run --steps 20 --data ontology_world_50.txt"
