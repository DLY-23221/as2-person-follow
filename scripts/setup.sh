#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
build=${1:-cu128}
case "$build" in cpu|cu128) ;; *) echo "Usage: bash scripts/setup.sh [cu128|cpu]" >&2; exit 2 ;; esac
PY=${FOLLOW_PYTHON:-python3.10}
"$PY" -c 'import sys; assert sys.version_info[:2]==(3,10), "Use CPython 3.10"'
if [[ ! -x .venv/bin/python ]]; then
    "$PY" -m venv .venv
fi
py=.venv/bin/python
"$py" -m pip install --upgrade pip
"$py" -m pip install "torch==2.8.0+$build" "torchvision==0.23.0+$build" --index-url "https://download.pytorch.org/whl/$build"
"$py" -m pip install -r requirements.txt
"$py" -m pip check
"$py" scripts/weights.py
unset AS2_PYTHON
bash follow.sh --check
bash follow.sh --sdk-check
bash follow.sh --model-check
if [[ $build == cu128 ]]; then
    "$py" - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit('未检测到 CUDA，请检查显卡驱动。也可使用 CPU 环境执行离线自检。')
print('CUDA smoke:',torch.cuda.get_device_name(0),torch.ones(2,device='cuda').sum().item())
PY
fi

