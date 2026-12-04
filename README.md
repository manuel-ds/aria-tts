# Aria

**A tiny Italian voice, built from scratch.** Aria reads written Italian aloud in a female voice, neutral or with emotion: joy, anger, sadness and fear, chosen from the words of each sentence or set by hand. It has 6.1 million parameters (25 MB) and, on a single CPU thread, generates audio about 50 times faster than real time.

The model, the phonemizer, the synthesizer and the dataset tools are all written from scratch in this repository: no forks, only basic libraries (PyTorch, NumPy) and cleanly licensed models. The starting idea comes from [tiny-voca](https://github.com/n4ze3m/tiny-voca), an English project with the same goals; the linguistic part is rebuilt for Italian.

> *Ciao, piacere di conoscerti! Sono una voce italiana nata da zero: piccola abbastanza da stare in tasca, e veloce abbastanza da non farti mai aspettare. Posso leggerti un messaggio, raccontarti una storia, o semplicemente farti compagnia. Allora, da dove cominciamo?*
>
> 🔊 [Listen to Aria](docs/audio/aria.m4a)

| Emotion, read from the words | Sentence | Listen |
|---|---|---|
| joy | *Che bella notizia, non vedo l'ora di raccontarlo a tutti!* | [🔊](docs/audio/emotion_joy.m4a) |
| anger | *Te l'ho detto mille volte di non toccare le mie cose!* | [🔊](docs/audio/emotion_anger.m4a) |
| sadness | *Mi manca tanto, ogni sera guardo le sue foto.* | [🔊](docs/audio/emotion_sadness.m4a) |
| fear | *Hai sentito anche tu quel rumore in cantina?* | [🔊](docs/audio/emotion_fear.m4a) |
| neutral, a long sentence | *Il museo resterà chiuso per lavori fino alla fine di marzo; nel frattempo le opere più importanti saranno esposte nella biblioteca comunale, che per l'occasione allungherà l'orario di apertura anche la domenica.* | [🔊](docs/audio/long.m4a) |

## How it works

```
text ─► normalization ─► phonemizer ─► neural network ─► parameters ─► synthesizer ─► audio at 24 kHz
        ("15" → "quindici") (letters → sounds,  (6.1 million      (pitch, spectral  (fixed math:
                             stress included)    parameters)       envelopes)        comb + noise)
```

- **Before the network** come hand-written rules: text normalization (numbers, dates, acronyms, foreign words) and a phonemizer that also decides where the stress falls. If Aria gets a stress wrong, you fix the dictionary: no retraining needed.
- **The network** is a small non-autoregressive transformer in the style of FastSpeech 2. It predicts how long each sound lasts, where to pause, the melody and, for every 10 ms frame, the shape of the vocal tract filter. A flow-matching "painter" can draw alternative melodies, and during training an Italian BERT acts as a linguistic teacher.
- **After the network** comes a differentiable source-filter synthesizer with no learned parameters (DDSP). It imitates the vocal folds (a comb of harmonics) and the mouth (a filter); the error measured on the audio flows back through it into the network. A short GAN phase with period and resolution critics sharpens the sound.
- **Emotions** enter as four numbers (joy, anger, sadness, fear) that gently modulate the network (FiLM layers, exactly neutral at zero). Which emotion a sentence has is decided by a separate 80 KB **word reader**: a small model over words and pieces of words, trained from scratch.

## Training data

Aria learned from **20.9 hours of sentences** (17,248 clips) read by a synthetic voice, "voice 7": a native-sounding Italian voice designed with Qwen3-TTS (Apache 2.0) and chosen among 32 candidates, first with Whisper and then by ear in blind listening tests. The sentences come from Mozilla Common Voice (CC0), from public-domain novels in the M-AILABS dataset, and from templates with numbers and modern words; 1,200 of them are long passages of 25–45 words, so that Aria learns the melody of long sentences. Whisper checked every clip, and misread ones were generated again.

The emotions were learned afterwards, in a short second phase, from about 1,100 emotional clips: Qwen3-TTS "actresses" read emotional sentences, ChatterboxVC (MIT) turned them into voice 7, and the emotion recognizer emotion2vec+ kept only the clips where the emotion was really audible. During that phase the part of the network that reads the text stays frozen, so the pronunciation stays the neutral voice's own.

The word reader learned from 5,466 labelled sentences and from 2,171 everyday sentences (chats, emails, reviews, phone calls…) written and labelled by an open language model, Qwen3-8B (Apache 2.0), used only as a teacher. On sentences it never saw, it picks the right emotion 92% of the time.

Training took 50,000 steps plus 30,000 GAN steps, then 6,000 + 8,000 steps for the emotions: about 5 hours on one RTX 4090.

## How the voice evolved during training

The introduction sentence, spoken by the models saved along the way:

| Model | Listen |
|---|---|
| Phase 1, step 10,000 (about 25 minutes of training) | [🔊](docs/audio/aria_phase1_step_010000.m4a) |
| End of phase 1 (step 50,000): intelligible, but metallic | [🔊](docs/audio/aria_phase1_step_050000.m4a) |
| GAN, step 10,000 | [🔊](docs/audio/aria_gan_step_010000.m4a) |
| GAN, step 30,000: the neutral voice | [🔊](docs/audio/aria_gan_step_030000.m4a) |
| **With emotions: Aria** | [🔊](docs/audio/aria.m4a) |
| For comparison: version 3, "voice 6", no emotions | [🔊](docs/audio/v3/aria.m4a) |
| For comparison: version 2, trained on a real audiobook voice (16 kHz) | [🔊](docs/audio/v2_riccardo.m4a) |

Compared with version 3, on sentences it never trained on, Whisper misreads 1.1% of the letters instead of 1.3%, and on long passages its melody spans 92% of the pitch range of the voice it learned from (version 3, measured the same way: 53%).

## Try it

You need [uv](https://docs.astral.sh/uv/). From the project folder:

```bash
uv sync                          # creates the environment and installs the dependencies
uv run python -m aria.speak      # type a sentence, press enter, and hear it right away
```

The first time, the model (25 MB) is downloaded from [Hugging Face](https://huggingface.co/manueldona/aria-tts) into `data/models/`. If you have an older Aria there, delete `data/models/aria.safetensors` to get this one. More examples:

```bash
uv run python -m aria.speak --demo                                 # 6 ready-made sentences, different every time
uv run python -m aria.speak "Ci vediamo domani alle 8?"            # a single sentence
uv run python -m aria.speak "Ciao!" -o ciao.wav                    # save instead of playing
uv run python -m aria.speak --emotion gioia "Abbiamo vinto!"       # choose the emotion (default: read from the words)
uv run python -m aria.speak --emotion neutral                       # always neutral
uv run python -m aria.speak --emotion "paura:0.7,tristezza:0.4"    # a blend
uv run python -m aria.speak --speed 0.9 --pitch 1.1                # a bit slower and higher
uv run python -m aria.speak --melody painter --expressiveness 1.5  # a livelier melody
```

In interactive mode the same knobs turn on the fly: `:emotion rabbia`, `:emotion auto`, `:intensity 1.3`, `:speed 0.8`, `:pitch 1.2`, `:melody painter`, `:expressiveness 1.5`, `:seed 3`, `:jitter 0.1`, `:tail 0.08`, `:save`. An empty line quits.

From Python:

```python
from aria import audio
from aria.emotion import vector
from aria.speak import default_model, model_phonemes
from aria.train import load

model = load(default_model())
wave = model.speak(model_phonemes("Ci vediamo domani alle 8?")).numpy()
audio.write_wav("hello.wav", 0.9 * wave / abs(wave).max(), model.c.sr)
happy = model.speak(model_phonemes("Abbiamo vinto!"), emotion=vector("joy")).numpy()
```

The emotion reader on its own: `uv run python -m aria.emotion_text "Hai sentito anche tu quel rumore?"`.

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
# 1. on the laptop: pick the sentences (Common Voice, novels, template sentences, long passages)
uv run --group data python -m aria.synthetic common-voice
uv run --group data python -m aria.synthetic sentences
uv run --group data python -m aria.synthetic long

# 2. on one GPU pod (RTX 4090), the whole recipe, resumable: voice 7 reads the sentences and Whisper
#    checks them; trimming, alignment, measurements and BERT vectors; the emotional clips (actresses →
#    ChatterboxVC → emotion2vec+ filter) while phase 1 trains; then the GAN and the two emotion phases.
#    With HF_REPO the dataset ends up in a private Hugging Face dataset.
HF_REPO=USER/NAME bash scripts/pod_v4.sh

# 3. the word reader (on the laptop, a few seconds): hand-labelled sentences plus the teacher's,
#    which scripts/emotion_teacher.py writes and labels with Qwen3-8B on a GPU
uv run python -m aria.emotion_text train
```

Generating the sentences needs voice 7's fingerprint (reference audio and description) in `data/qwen_voice/`. For a quick trial on a laptop, with a few clips:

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
| `src/aria/emotion.py`, `emotion_text.py` | the emotions: labels and datasets; the 80 KB word reader |
| `src/aria/synthetic.py`, `dataset.py`, `teacher.py`, `hub.py` | the dataset: sentences, generation, trimming, alignment, measurements, BERT, Hugging Face |
| `src/aria/speak.py`, `exam.py`, `web.py` | making the model speak; comparing models (Whisper, modern sentences, blind listening); export for the browser |
| `src/aria/legacy.py` | reads models and datasets saved by the first, Italian-named versions of the code |
| `scripts/` | the commands for the GPU pod: environment, dataset, emotional clips, training, the reader's teacher |
| `tests/` | the automated tests |

## Credits and licenses

The code is released under the [MIT license](LICENSE). What we build on:

- **Qwen3-TTS** (Apache 2.0): designed and read voice 7, and the emotional "actresses", only to build the dataset.
- **ChatterboxVC** by Resemble AI (MIT): turned the actresses into voice 7, only to build the dataset.
- **emotion2vec+ large** (FunASR model license): kept only the clearly emotional clips, only to build the dataset.
- **Qwen3-8B** (Apache 2.0): wrote and labelled sentences for the word reader, as a teacher only.
- **Mozilla Common Voice** (CC0): most of the sentences.
- **M-AILABS Speech Dataset**: the novels' texts (public domain) and the voice of versions 1 and 2. Its copyright notice is in [src/aria/resources/mailabs_license.txt](src/aria/resources/mailabs_license.txt).
- **Italian wav2vec2** (Apache 2.0): alignment and clip checks. **Whisper small** (Apache 2.0): sentence checks and the exam. **Italian BERT** by dbmdz (MIT): the linguistic teacher, during training only.
