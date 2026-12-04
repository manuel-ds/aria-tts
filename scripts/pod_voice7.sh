#!/bin/bash
# Pilot "voice 7" on a Runpod GPU pod (see scripts/voice7_pilot.py).
#   /workspace/v7/voice7_pilot.py, /workspace/v7/out/anchors/{voice6.flac,voice6.txt,r4971.wav}
#   STEP=smoke first (a few minutes), then STEP=all.
set -euo pipefail
export HF_HOME=/workspace/hf HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1
STEP=${STEP:-all}
if [ ! -x /root/venv_qwen/bin/python ]; then
    python3 -m venv --system-site-packages /root/venv_qwen
    /root/venv_qwen/bin/pip install -q --upgrade pip
    /root/venv_qwen/bin/pip install -q qwen-tts soundfile hf_transfer
fi
/root/venv_qwen/bin/python -c "import torch, transformers; print('torch', torch.__version__, '· transformers', transformers.__version__, '·', torch.cuda.get_device_name(0))"
cd /workspace/v7
if [ "$STEP" = smoke ]; then OUT=/workspace/v7/smoke; mkdir -p $OUT; cp -r out/anchors $OUT/; else OUT=/workspace/v7/out; fi
/root/venv_qwen/bin/python voice7_pilot.py "$STEP" --out "$OUT"
echo "=== finished $STEP $(date +%H:%M) ==="
