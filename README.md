# Aria

**A tiny Italian voice, built from scratch.** Aria reads written Italian aloud in a female voice. It has 5.7 million parameters (23 MB) and, on a single CPU thread, generates audio about 56 times faster than real time.

The model, the phonemizer, the synthesizer and the dataset tools are all written from scratch in this repository: no forks, only basic libraries (PyTorch, NumPy) and cleanly licensed models. The starting idea comes from [tiny-voca](https://github.com/n4ze3m/tiny-voca), an English project with the same goals; the linguistic part is rebuilt for Italian.

> *Ciao, piacere di conoscerti! Sono una voce italiana nata da zero: piccola abbastanza da stare in tasca, e veloce abbastanza da non farti mai aspettare. Posso leggerti un messaggio, raccontarti una storia, o semplicemente farti compagnia. Allora, da dove cominciamo?*
>
> 🔊 [Listen to Aria](docs/audio/aria.m4a)

## How it works

```
text ─► normalization ─► phonemizer ─► neural network ─► parameters ─► synthesizer ─► audio at 24 kHz
        ("15" → "quindici") (letters → sounds,  (5.7 million      (pitch, spectral  (fixed math:
                             stress included)    parameters)       envelopes)        comb + noise)
```

- **Before the network** come hand-written rules: text normalization (numbers, dates, acronyms, foreign words) and a phonemizer that also decides where the stress falls. If Aria gets a stress wrong, you fix the dictionary: no retraining needed.
- **The network** is a small non-autoregressive transformer in the style of FastSpeech 2. It predicts how long each sound lasts, where to pause, the melody and, for every 10 ms frame, the shape of the vocal tract filter. A flow-matching "painter" can draw alternative melodies, and during training an Italian BERT acts as a linguistic teacher.
- **After the network** comes a differentiable source-filter synthesizer with no learned parameters (DDSP). It imitates the vocal folds (a comb of harmonics) and the mouth (a filter); the error measured on the audio flows back through it into the network. A short GAN phase with period and resolution critics sharpens the sound.

Aria learned from **16.3 hours of sentences** read by a synthetic voice, "voice 6", designed with Qwen3-TTS (Apache 2.0) and picked by ear among 18 candidates. The sentences come from Mozilla Common Voice (CC0), from public-domain novels in the M-AILABS dataset, and from templates with numbers and modern words; Whisper checked every one of them. Training took 50,000 steps plus 30,000 GAN steps: a little over 3 hours on one GPU.

## How the voice evolved during training

The same validation question, *"È di sopra?"* ("Is it upstairs?"), spoken by Aria during training (sentences it never trained on):

| When | Listen |
|---|---|
| Phase 1, step 2,000 (a few minutes of training) | [🔊](docs/audio/question_phase1_step002000.m4a) |
| Phase 1, step 4,000 | [🔊](docs/audio/question_phase1_step004000.m4a) |
| Phase 1, step 10,000 | [🔊](docs/audio/question_phase1_step010000.m4a) |
| Phase 1, end (step 50,000) | [🔊](docs/audio/question_phase1_step050000.m4a) |
| GAN, end (Aria) | [🔊](docs/audio/question_gan_step030000.m4a) |

The introduction sentence, spoken by the saved models:

| Model | Listen |
|---|---|
| End of phase 1: intelligible, but metallic | [🔊](docs/audio/aria_phase1_step050000.m4a) |
| GAN, step 10,000 | [🔊](docs/audio/aria_gan_step010000.m4a) |
| GAN, step 20,000 | [🔊](docs/audio/aria_gan_step020000.m4a) |
| **GAN, step 30,000: Aria** | [🔊](docs/audio/aria.m4a) |
| For comparison: version 2, trained on a real audiobook voice (16 kHz) | [🔊](docs/audio/v2_riccardo.m4a) |

## Try it

You need [uv](https://docs.astral.sh/uv/). From the project folder:

```bash
uv sync                          # creates the environment and installs the dependencies
uv run python -m aria.speak      # type a sentence, press enter, and hear it right away
```

The first time, the model (23 MB) is downloaded from [Hugging Face](https://huggingface.co/manueldona/aria-tts) into `data/models/`. More examples:

```bash
uv run python -m aria.speak --demo                                 # 6 ready-made sentences, different every time
uv run python -m aria.speak "Ci vediamo domani alle 8?"            # a single sentence
uv run python -m aria.speak "Ciao!" -o ciao.wav                    # save instead of playing
uv run python -m aria.speak --speed 0.9 --pitch 1.1                # a bit slower and higher
uv run python -m aria.speak --melody painter --expressiveness 1.5  # a livelier melody
```

In interactive mode the same knobs turn on the fly: `:speed 0.8`, `:pitch 1.2`, `:melody painter`, `:expressiveness 1.5`, `:seed 3`, `:jitter 0.1`, `:tail 0.08`, `:save`. An empty line quits.

From Python:

```python
from aria import audio
from aria.speak import default_model, model_phonemes
from aria.train import load

model = load(default_model())
wave = model.speak(model_phonemes("Ci vediamo domani alle 8?")).numpy()
audio.write_wav("hello.wav", 0.9 * wave / abs(wave).max(), model.c.sr)
```

## The language tools

```bash
uv run python -m aria.normalize "Il 15/3/2026 alle 15:30 ho speso 34,50 €"   # numbers, dates, prices in words
uv run python -m aria.phonemes "Ci vediàmo àlle òtto?"                       # from letters to sounds
uv run python -m aria.phonemes --explain "ghiàccio"                          # the rule used for each letter
uv run python -m aria.stress divano farmacia guardatelo                      # where the stress falls, and why
uv run python -m aria.stress --verify                                        # score on a held-out word list
```

The dictionaries are plain text files in [src/aria/resources/](src/aria/resources/): `stress.txt` (words whose stress can't be predicted), `imperatives.txt` (imperatives that take attached pronouns), `foreign_words.txt` (how an Italian reads *computer* or *weekend*).

## Train it from scratch

The heavy steps run on a rented GPU (we used Runpod); the light ones on a laptop.

```bash
# 1. on the laptop: pick the sentences (Common Voice, novels, template sentences)
uv run --group data python -m aria.synthetic common-voice
uv run --group data python -m aria.synthetic sentences

# 2. on the GPU pod: voice 6 reads the sentences, Whisper checks them, then trimming, alignment,
#    measurements and BERT vectors; with HF_REPO everything ends up in a private Hugging Face dataset
HF_REPO=USER/NAME bash scripts/pod_synthetic.sh

# 3. on the GPU pod: phase 1 from scratch, then the GAN
DATA=/workspace/data_v3 RUN=v3_phase1 STEPS=50000 EXTRA="--teacher --click 16" bash scripts/pod_train.sh
DATA=/workspace/data_v3 RUN=v3_gan STEPS=30000 \
    EXTRA="--gan --start-from /workspace/runs/v3_phase1/model.pt --teacher --learning-rate 1e-4 --sound-weight 15 --imitation-weight 1 --predicted-prosody 0.5" \
    bash scripts/pod_train.sh
```

Generating the sentences needs voice 6's fingerprint (reference audio and description) in `data/qwen_voice/`. For a quick trial on a laptop, with a few clips:

```bash
uv run --group data python -m aria.dataset all --folder data/trial --limit 30
uv run python -m aria.train --data data/trial --output data/runs/trial --steps 400 --batch 4 --learning-rate 1e-3
uv run --group data python -m aria.metrics data/runs/trial   # loss curves and intelligibility of the samples
```

To run the tests: `uv run pytest`.

## What's in the repository

| Where | What |
|---|---|
| `src/aria/normalize.py`, `phonemes.py`, `stress.py`, `letters.py`, `inventory.py` | from text to phonemes: normalization, pronunciation rules, stress |
| `src/aria/audio.py`, `synth.py` | sound on the computer: spectrograms, pitch, the source-filter synthesizer |
| `src/aria/model.py`, `critics.py`, `train.py`, `metrics.py` | the network, the GAN critics, training and its curves |
| `src/aria/synthetic.py`, `dataset.py`, `teacher.py`, `hub.py` | the dataset: sentences, generation, trimming, alignment, measurements, BERT, Hugging Face |
| `src/aria/speak.py`, `exam.py` | making the model speak; comparing models (Whisper, modern sentences, blind listening) |
| `src/aria/legacy.py` | reads models and datasets saved by the first, Italian-named versions of the code |
| `scripts/` | the commands for the GPU pod: environment, dataset, training |
| `tests/` | the automated tests |

## Credits and licenses

The code is released under the [MIT license](LICENSE). What we build on:

- **Qwen3-TTS** (Apache 2.0): designed and read voice 6, only to build the dataset.
- **Mozilla Common Voice** (CC0): most of the sentences.
- **M-AILABS Speech Dataset**: the novels' texts (public domain) and the voice of versions 1 and 2. Its copyright notice is in [src/aria/resources/mailabs_license.txt](src/aria/resources/mailabs_license.txt).
- **Italian wav2vec2** (Apache 2.0): alignment and clip checks. **Whisper small** (Apache 2.0): sentence checks and the exam. **Italian BERT** by dbmdz (MIT): the linguistic teacher, during training only.
