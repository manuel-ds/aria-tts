#!/bin/bash
# The Python environment on the pod (in /root/venv, on the container disk: it must be rebuilt on
# every new pod). Used by the other pod_*.sh scripts; if it is already there, it does nothing.
set -euo pipefail
if [ ! -x /root/venv/bin/python ]; then
    # Reuse the PyTorch already installed in the image, matched to the machine's driver:
    # downloading another version means several GB and many minutes.
    python3 -m venv --system-site-packages /root/venv
    /root/venv/bin/pip install -q --upgrade pip
    # hf_transfer: some machines enable fast downloads (HF_HUB_ENABLE_HF_TRANSFER=1)
    /root/venv/bin/pip install -q numpy transformers huggingface_hub hf_transfer
    /root/venv/bin/pip install -q --no-deps -e /workspace/voice
fi
/root/venv/bin/python -c "import torch; print('torch', torch.__version__, '· GPU:', torch.cuda.get_device_name(0))"
