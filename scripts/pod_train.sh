#!/bin/bash
# Trains the model on a Runpod pod, after scripts/pod_dataset.sh or scripts/pod_synthetic.sh.
#     RUN=first STEPS=50000 setsid nohup bash scripts/pod_train.sh > /workspace/train.log 2>&1 < /dev/null &
# If the run already exists (there is a last.pt), it resumes where it stopped.
#
# First it copies the dataset to the pod's local disk (/root/data), which reads many small files
# much faster than the /workspace network disk: about 5 GB must be free on the container disk.
# If the dataset is in $DATA it is copied from there; otherwise it is downloaded again from
# Hugging Face (HF_REPO, HF_PREFIX, with the token in HF_TOKEN). Done once per pod; with
# LOCAL_DATA=no the data is read from $DATA directly.
# Version 3 (Aria, synthetic voice): DATA=/workspace/data_v3 HF_PREFIX=voce6.
set -euo pipefail
export PYTHONUNBUFFERED=1
export HF_HOME=/workspace/hf     # Hugging Face models (BERT, datasets): downloaded once
cd /workspace/voice
bash scripts/pod_setup.sh

DATA=${DATA:-/workspace/data}
if [ "${LOCAL_DATA:-yes}" != "no" ]; then
    if [ ! -f /root/data/.ready ]; then
        mkdir -p /root/data
        if [ -f "$DATA/manifest.jsonl" ]; then
            echo "=== copying the dataset to the local disk ($(du -sh $DATA | cut -f1))"
            time tar -C "$DATA" -cf - --exclude ./raw --exclude ./mailabs . | tar -C /root/data -xf - --no-same-owner
        else
            echo "=== downloading the dataset again from Hugging Face"
            time /root/venv/bin/python -m aria.hub download --repo "${HF_REPO:?HF_REPO is missing}" --folder /root/data \
                --prefix "${HF_PREFIX:-}"
        fi
        touch /root/data/.ready
    fi
    DATA=/root/data
fi

/root/venv/bin/python -m aria.train \
    --data "$DATA" \
    --output "/workspace/runs/${RUN:-first}" \
    --steps "${STEPS:-50000}" \
    --batch "${BATCH:-16}" \
    --sample-every "${SAMPLE_EVERY:-2000}" \
    ${EXTRA:-}   # e.g. EXTRA="--gan --start-from /workspace/runs/first/model.pt --learning-rate 1e-4 --sound-weight 15"
