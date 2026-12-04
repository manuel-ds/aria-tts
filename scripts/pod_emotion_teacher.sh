#!/bin/bash
# The emotion teacher (scripts/emotion_teacher.py) on a small GPU pod (L4, 24 GB): first the exams (to
# judge the teacher), then the hand-labelled sentences (to calibrate it), then new sentences in many
# styles and the unlabelled corpus (Common Voice + novels), all scored with soft labels.
#     setsid nohup bash scripts/pod_emotion_teacher.sh > /workspace/teacher.log 2>&1 < /dev/null &
set -euo pipefail
[ -f /etc/rp_environment ] && { set -a; source /etc/rp_environment; set +a; }
export HF_HOME=/workspace/hf HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1
cd /workspace/voice
T=data/emotion_teacher
if [ ! -x /root/venv_llm/bin/python ]; then
    python3 -m venv --system-site-packages /root/venv_llm
    /root/venv_llm/bin/pip install -q -U transformers accelerate hf_transfer
fi
PY=/root/venv_llm/bin/python
run() { [ -f "$T/$2" ] || $PY scripts/emotion_teacher.py score --input "$T/$1" --output "$T/$2"; }
echo "=== exam ($(date +%H:%M))";   run exam.jsonl exam_scored.jsonl
echo "=== dev ($(date +%H:%M))";    run dev.jsonl dev_scored.jsonl
echo "=== write ($(date +%H:%M))"
[ -f "$T/written.jsonl" ] || $PY scripts/emotion_teacher.py write --output "$T/written.jsonl"
echo "=== written ($(date +%H:%M))"; run written.jsonl written_scored.jsonl
echo "=== corpus ($(date +%H:%M))";  run corpus.jsonl corpus_scored.jsonl
echo "=== ALL DONE ($(date +%H:%M))"
