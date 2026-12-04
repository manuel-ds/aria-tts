#!/bin/bash
# Aria v4 on one Runpod pod (RTX 4090), end to end. The recipe is v3's plus the v2 emotions, with two
# changes: the teacher is voice 7 (data/qwen_voice/voice7.*, a native-sounding designed voice) and the
# dataset adds 1,200 long passages (25–45 words, data/synthetic/long_sentences.jsonl).
#     HF_REPO=USER/NAME setsid nohup bash scripts/pod_v4.sh > /workspace/v4.log 2>&1 < /dev/null &
#
#   1. voice 7 reads the 16,800 v3 sentences and the long passages (aria.synthetic generate)
#   2. trimming, alignment, measurements, BERT vectors (aria.dataset, aria.teacher); a backup goes to
#      Hugging Face as voce7/ in the background
#   3. phase 1 from scratch (50k steps), while the v2 emotional data is made for voice 7 on the same GPU:
#      VoiceDesign actresses → ChatterboxVC to voice 7 → emotion2vec+ filter (scripts/generate_emotions_v2.py)
#   4. the GAN (30k steps), as in v3
#   5. the emotions, as in v2: micro-phase 1 (6k, frozen encoder, FiLM + CFG) and a brief GAN (8k)
#
# Every stage leaves a marker in /workspace/v4/: running the script again skips what is done
# (generation and training also resume from where they stopped).
#
# PROSODY_PATIENCE=3: in phase 1 the prosody parts (reading, durations, pauses, pitch, melody) go back
# to their best state and stop learning after 3 validations without improvement, and the GAN only
# polishes the sound (in v3 they memorized the training sentences after ~10k steps: pauses on
# validation 0.12 → 0.30). Without it: exactly the v3 recipe.
set -euo pipefail
[ -f /etc/rp_environment ] && { set -a; source /etc/rp_environment; set +a; }   # HF_TOKEN
export HF_HOME=/workspace/hf HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /workspace/voice
MARK=/workspace/v4
DATA=/workspace/data_v4
EMO=/workspace/data_emotions_v4
RUNS=/workspace/runs
VOICE=voice7
mkdir -p "$MARK" "$RUNS"

todo() { if [ -f "$MARK/$1.done" ]; then echo "=== $1: already done"; return 1; fi; echo "=== $1 ($(date +%H:%M))"; }
done_() { touch "$MARK/$1.done"; }

if todo environment; then
    bash scripts/pod_setup.sh
    /root/venv/bin/pip install -q -U qwen-tts soundfile
    apt-get update -qq && apt-get install -y -qq ffmpeg sox libsox-fmt-all > /dev/null 2>&1 || true
    if [ ! -x /root/venv_qwen/bin/python ]; then
        python3 -m venv --system-site-packages /root/venv_qwen
        /root/venv_qwen/bin/pip install -q --upgrade pip
        /root/venv_qwen/bin/pip install -q qwen-tts soundfile transformers huggingface_hub hf_transfer
        /root/venv_qwen/bin/pip install -q --no-deps -e /workspace/voice
    fi
    if [ ! -x /root/venv_cb/bin/python ]; then
        python3 -m venv --system-site-packages /root/venv_cb
        /root/venv_cb/bin/pip install -q --upgrade pip
        /root/venv_cb/bin/pip install -q --no-deps chatterbox-tts
        /root/venv_cb/bin/pip install -q s3tokenizer conformer diffusers resemble-perth omegaconf librosa soundfile \
            safetensors huggingface_hub hf_transfer einops transformers
        /root/venv_cb/bin/pip install -q --no-deps -e /workspace/voice
    fi
    if [ ! -x /root/venv_ser/bin/python ]; then
        python3 -m venv --system-site-packages /root/venv_ser
        /root/venv_ser/bin/pip install -q --upgrade pip
        /root/venv_ser/bin/pip install -q funasr modelscope soundfile hf_transfer
        /root/venv_ser/bin/pip install -q --no-deps -e /workspace/voice
    fi
    if [ -n "${HF_REPO:-}" ]; then
        /root/venv/bin/python -m aria.hub check --repo "$HF_REPO"   # right away, before hours of work
    fi
    done_ environment
fi

if todo generate; then
    for s in data/synthetic/sentences.jsonl data/synthetic/long_sentences.jsonl; do
        time /root/venv/bin/python -m aria.synthetic generate --sentences "$s" --folder "$DATA" \
            --voice-name "$VOICE" --batch "${BATCH:-16}"
    done
    done_ generate
fi

if todo dataset; then
    time /root/venv/bin/python -m aria.dataset all --folder "$DATA" --source synthetic
    time /root/venv/bin/python -m aria.teacher --folder "$DATA"
    done_ dataset
fi

if [ -n "${HF_REPO:-}" ] && [ ! -f "$MARK/upload.done" ]; then
    echo "=== backup of the dataset on Hugging Face, in the background ($(date +%H:%M))"
    ( /root/venv/bin/python -m aria.hub upload --repo "$HF_REPO" --folder "$DATA" --prefix voce7 --voice data/qwen_voice \
        > /workspace/v4_upload.log 2>&1 && touch "$MARK/upload.done" ) &
fi

# the dataset on the container disk: many small files read much faster than from /workspace
if [ ! -f /root/data/.ready ]; then
    echo "=== copying the dataset to the local disk ($(du -sh $DATA | cut -f1))"
    mkdir -p /root/data
    tar -C "$DATA" -cf - --exclude ./raw . | tar -C /root/data -xf - --no-same-owner
    touch /root/data/.ready
fi

emotional_data() {
    # the v2 recipe, unchanged, with voice 7 as the target of the voice conversion
    set -e
    if [ ! -f "$MARK/emotions_stage1.done" ]; then
        /root/venv_qwen/bin/python scripts/generate_emotions_v2.py stage1 --sentences data/synthetic/emotions_v2.jsonl \
            --folder "$EMO" --batch "${EMO_BATCH:-8}"
        touch "$MARK/emotions_stage1.done"
    fi
    if [ ! -f "$MARK/emotions_convert.done" ]; then
        /root/venv_cb/bin/python scripts/generate_emotions_v2.py convert --ref "data/qwen_voice/${VOICE}_reference.flac" \
            --folder "$EMO"
        touch "$MARK/emotions_convert.done"
    fi
    if [ ! -f "$MARK/emotions_filter.done" ]; then
        /root/venv_ser/bin/python scripts/generate_emotions_v2.py filter-ser --folder "$EMO" --min-score 0.25 --max-neutral 0.55
        touch "$MARK/emotions_filter.done"
    fi
    if [ ! -f "$MARK/emotions_dataset.done" ]; then
        /root/venv/bin/python -m aria.dataset all --folder "$EMO" --source synthetic --emotion-loudness
        /root/venv/bin/python -m aria.emotion label --folder "$EMO" --validation 100
        touch "$MARK/emotions_dataset.done"
    fi
}

EMO_PID=""
if [ ! -f "$MARK/emotions_dataset.done" ]; then
    echo "=== emotional data (v2 recipe → $VOICE), in the background during phase 1 ($(date +%H:%M))"
    emotional_data > /workspace/v4_emotions.log 2>&1 &
    EMO_PID=$!
fi

if todo phase1; then
    time /root/venv/bin/python -m aria.train --data /root/data --output "$RUNS/v4_phase1" \
        --steps 50000 --batch 16 --sample-every 2000 --teacher --click 16 \
        ${PROSODY_PATIENCE:+--prosody-patience $PROSODY_PATIENCE}
    done_ phase1
fi

if todo gan; then
    time /root/venv/bin/python -m aria.train --data /root/data --output "$RUNS/v4_gan" \
        --steps 30000 --batch 16 --sample-every 2000 \
        --gan --start-from "$RUNS/v4_phase1/model.pt" --teacher --learning-rate 1e-4 --sound-weight 15 \
        --imitation-weight 1 --predicted-prosody 0.5 ${PROSODY_PATIENCE:+--freeze-prosody}
    done_ gan
fi

if [ -n "$EMO_PID" ]; then
    echo "=== waiting for the emotional data ($(date +%H:%M))"
    wait "$EMO_PID" || { echo "the emotional data failed: see /workspace/v4_emotions.log"; exit 1; }
fi

if todo emotions_merge; then
    rm -rf /root/data_both
    /root/venv/bin/python -m aria.emotion merge --neutral /root/data --emotional "$EMO" --output /root/data_both
    done_ emotions_merge
fi

if todo emotions_p1; then
    time /root/venv/bin/python -m aria.train --data /root/data_both --output "$RUNS/v4_emotions_p1" \
        --steps 6000 --batch 16 --sample-every 1500 \
        --start-from "$RUNS/v4_gan/model.pt" --emotion --freeze-encoder \
        --learning-rate 2e-4 --emotion-lr 5.0 \
        --sound-weight 2.0 --prosody-weight 3.0 --melody-weight 2.0 --emotion-weight 2.0 \
        --emotion-share 0.45 --decoupled-share 0.25 --emotion-dropout 0.15
    done_ emotions_p1
fi

if todo emotions_gan; then
    time /root/venv/bin/python -m aria.train --data /root/data_both --output "$RUNS/v4_emotions_gan" \
        --steps 8000 --batch 16 --sample-every 2000 \
        --gan --start-from "$RUNS/v4_emotions_p1/model.pt" --critics-from "$RUNS/v4_gan/last.pt" \
        --emotion --freeze-encoder \
        --learning-rate 1e-4 --emotion-lr 2.0 \
        --sound-weight 15.0 --imitation-weight 1.0 --prosody-weight 2.5 --melody-weight 1.5 --emotion-weight 1.5 \
        --predicted-prosody 0.5 --emotion-share 0.40 --decoupled-share 0.25 --emotion-dropout 0.15
    done_ emotions_gan
fi

wait || true   # the Hugging Face backup, if still running
echo "=== ALL DONE ($(date +%H:%M))"
