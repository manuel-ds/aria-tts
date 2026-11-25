#!/bin/bash
# The synthetic dataset (version 3) on a Runpod pod: voice 6 reads the sentences, then they are
# prepared like M-AILABS (trimming, alignment, measurements), the BERT vectors are computed and
# everything is uploaded to Hugging Face in the voce6/ subfolder.
#     HF_REPO=USER/NAME setsid nohup bash scripts/pod_synthetic.sh > /workspace/synthetic.log 2>&1 < /dev/null &
# Generation can be interrupted and resumed: running the script again only redoes the missing sentences.
set -euo pipefail
export HF_HOME=/workspace/hf     # downloaded models stay on the persistent disk
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # less "fragmented" GPU memory
cd /workspace/voice
DATA=${DATA:-/workspace/data_v3}

echo "=== environment"
bash scripts/pod_setup.sh
/root/venv/bin/pip install -q -U qwen-tts soundfile
if [ -n "${HF_REPO:-}" ]; then
    /root/venv/bin/python -m aria.hub check --repo "$HF_REPO"   # right away, before hours of work
fi

echo "=== generate ($(date +%H:%M))"
time /root/venv/bin/python -m aria.synthetic generate --sentences data/synthetic/sentences.jsonl --folder "$DATA" \
    --batch "${BATCH:-16}"   # with 24 the longest sentences don't fit in 24 GB
echo "=== dataset ($(date +%H:%M))"
time /root/venv/bin/python -m aria.dataset all --folder "$DATA" --source synthetic
echo "=== teacher ($(date +%H:%M))"
time /root/venv/bin/python -m aria.teacher --folder "$DATA"
if [ -n "${HF_REPO:-}" ]; then
    echo "=== hugging face ($(date +%H:%M))"
    time /root/venv/bin/python -m aria.hub upload --repo "$HF_REPO" --folder "$DATA" --prefix voce6 \
        --voice data/qwen_voice
fi
echo "=== done ($(date +%H:%M))"
