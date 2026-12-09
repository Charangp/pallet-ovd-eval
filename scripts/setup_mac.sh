#!/usr/bin/env bash
# One-time setup on an Apple Silicon Mac (M1-M4). Run from the repo folder:  bash scripts/setup_mac.sh
set -euo pipefail
PY=${PYTHON:-python3}
"$PY" -c 'import sys; assert sys.version_info >= (3, 10), "Python 3.10+ needed (brew install python@3.12)"'
"$PY" -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision            # the default macOS wheels include Apple GPU (mps) support
pip install -e ".[models,dev]"
python -c 'import torch; print("PyTorch", torch.__version__, "| Apple GPU (mps) available:", torch.backends.mps.is_available())'
pytest -q
echo
echo "Setup done. Next:"
echo "  source .venv/bin/activate"
echo "  export PYTORCH_ENABLE_MPS_FALLBACK=1"
echo "  python scripts/check_models.py      # downloads the 3 models once and runs each on one image"
