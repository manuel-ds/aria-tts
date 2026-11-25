#!/bin/bash
# Builds the M-AILABS dataset (versions 1 and 2) on a Runpod pod with the runpod/pytorch image.
# Run it from the project folder copied to /workspace/voice:
#     HF_REPO=USER/NAME setsid nohup bash scripts/pod_dataset.sh > /workspace/dataset.log 2>&1 < /dev/null &
# With HF_REPO the finished dataset (plus the BERT vectors) is uploaded to Hugging Face (aria.hub):
# the token must be in HF_TOKEN, which on the pod comes from a Runpod secret. Without HF_REPO it is skipped.
set -euo pipefail

export HF_HOME=/workspace/hf     # downloaded models stay on the persistent disk
export PYTHONUNBUFFERED=1        # messages show up in the log right away
cd /workspace/voice

echo "=== environment"
bash scripts/pod_setup.sh
if [ -n "${HF_REPO:-}" ]; then
    # right away, before an hour of work: does the token work? is the repository private?
    /root/venv/bin/python -m aria.hub check --repo "$HF_REPO"
fi

echo "=== dataset"
time /root/venv/bin/python -m aria.dataset all --folder /workspace/data --source mailabs
echo "=== teacher"
time /root/venv/bin/python -m aria.teacher --folder /workspace/data
if [ -n "${HF_REPO:-}" ]; then
    echo "=== hugging face"
    time /root/venv/bin/python -m aria.hub upload --repo "$HF_REPO" --folder /workspace/data
fi
echo "=== done"
