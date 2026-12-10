# Aria

**A tiny Italian voice, built from scratch, explained step by step.** Aria reads written Italian aloud in a female voice, neutral or with emotion (joy, anger, sadness, fear). The whole model has 6.1 million parameters (25 MB; 7 MB compressed for the browser) and, on a single CPU thread, speaks about 80 times faster than real time on a laptop (Apple M1). There is no neural vocoder and no borrowed model inside: the text rules, the network, the synthesizer and the dataset tools are all written in this repository.

▶️ [**Try it in your browser**](https://huggingface.co/spaces/manueldona/aria-tts) · 📦 [The model on Hugging Face](https://huggingface.co/manueldona/aria-tts)

This README is meant to be read like a short lesson: first we follow one sentence on its way from text to sound, then we see how Aria learned, what we measured, and how to rebuild everything yourself. The starting idea comes from [tiny-voca](https://github.com/n4ze3m/tiny-voca), an English project with the same goals; the Italian part is new.

## The journey of a sentence

Let's follow **"Ci vediamo alle 8?"** ("See you at 8?") from the keyboard to the loudspeaker. Every step names the file that does the work and a command you can run.

```
"Ci vediamo alle 8?"
   │ 1. normalization ........ rules        "Ci vediamo alle òtto?"
   │ 2. phonemes and stress .. rules        tʃ i | v e d j ˈa m o | ˈa lː e | ˈɔ tː o ?
   │ 3. how long each sound .. network      tʃ 60 ms · i 80 ms · … · tː 170 ms · o 110 ms
   │ 4. the melody ........... network      ~220 Hz, rising to 359 Hz on "otto": it's a question
   │ 5. the shape of the mouth network      60 numbers every 10 ms
   │ 6. the synthesizer ...... fixed math   a comb of harmonics + filtered noise
   ▼
 1.3 seconds of audio at 24 kHz
```

### 1. Normalization: from writing to words

A voice can't read "8", "15/3" or "€": it needs words. Hand-written rules turn numbers, dates, times, prices, acronyms and common foreign words into the words an Italian would say, and they already mark the stress where it isn't obvious: *8 → òtto*. Rules are better than learning here: they never invent, and a mistake is fixed by editing a line.

```bash
uv run python -m aria.normalize "Il 15/3/2026 alle 15:30 ho speso 34,50 €"
```
[`src/aria/normalize.py`](src/aria/normalize.py)

### 2. Phonemes and stress: from letters to sounds

Italian spelling is regular, so rules can turn letters into sounds (phonemes): *ci* is `tʃ i`, *gli* in *figlio* is a long `ʎː`. The hard part is **stress**, which spelling usually doesn't show: *vediàmo* but *pàrlano*, *àncora* (anchor) but *ancóra* (still). Aria uses rules for regular words and dictionaries for the exceptions. In the output, `ˈ` marks the stressed vowel, `ː` a double consonant, `ɔ` an open *o*, `|` the space between words:

```
tʃ i | v e d j ˈa m o | ˈa lː e | ˈɔ tː o ?
```

```bash
uv run python -m aria.phonemes --explain "ghiàccio"        # the rule used for each letter
uv run python -m aria.stress divano farmacia guardatelo    # where the stress falls, and why
```
[`src/aria/phonemes.py`](src/aria/phonemes.py), [`stress.py`](src/aria/stress.py) and the dictionaries in [`src/aria/resources/`](src/aria/resources/): `stress.txt` (words whose stress can't be predicted), `verbs.txt`, `imperatives.txt` (imperatives that take attached pronouns), `foreign_words.txt` (how an Italian reads *computer* or *weekend*). If Aria stresses a word wrongly, you fix it here: no retraining needed.

### 3. How long each sound lasts

Now the network starts. A small **transformer** reads the phonemes, each one in the context of its neighbours, and a **duration predictor** says how many 10 ms frames each sound lasts. It has learned, for example, that a double consonant is long: the `tː` of *otto* lasts 170 ms, the single `d` of *vediamo* 50 ms. A second head decides whether each comma or space becomes a real pause.

Think of a musician reading a score: the notes are written, but how long to hold each one is a choice. The duration predictor makes that choice.

### 4. The melody

Every 10 ms the network predicts the **pitch** (how high the voice is), whether the vocal folds vibrate (voicing) and the loudness. For our sentence the voice moves around 220 Hz and then **rises to 359 Hz on *otto***: Aria has understood it is a question. An optional flow-matching **"painter"** can draw other plausible melodies for the same sentence (`--melody painter`).

### 5. The shape of the mouth

The same sound, an *a*, sounds like *a* and not *i* because of the shape of the mouth, which strengthens some frequencies and weakens others. Every 10 ms the network describes this filter with **60 numbers for the voiced part and 60 for the breath**, plus the shape of the little "click" the vocal folds make at each vibration.

The network, part by part (6.1 million parameters in all):

| Part | Parameters | Job |
|---|---|---|
| text reader (encoder) and duration predictor | 2.07 M | step 3 and the pauses |
| decoder A | 0.99 M | step 4: melody, voicing, loudness |
| melody painter | 0.55 M | alternative melodies (optional) |
| decoder B | 2.50 M | step 5: the shape of the mouth |

[`src/aria/model.py`](src/aria/model.py)

### 6. The synthesizer: an instrument with no knobs to learn

The last step is fixed math, with no learned parameters. A **comb of harmonics** (the pitch and all its multiples) imitates the vocal folds; **filtered noise** imitates breath and hissing consonants like *s* and *f*; both go through the mouth filter of step 5. This is the old *source-filter* model of the voice, written in PyTorch so that it is **differentiable**: during training the error measured on the final audio flows back through the synthesizer into the network (the DDSP idea). The network learns to *play* an instrument instead of drawing the sound wave itself, which is why it can be so small.

[`src/aria/synth.py`](src/aria/synth.py)

### 7. Emotion: reading the mood of the words

Before speaking, an **80 KB word reader** looks at each sentence, word by word and also in pieces of words ("inaccettabil…", "…issima"), so it can guess even words it has never seen, and gives four numbers: joy, anger, sadness, fear. For our sentence it says neutral, 99%. Those four numbers gently steer the whole network through **FiLM layers**, which are exactly neutral when the numbers are zero. Joy raises the pitch, sadness lowers it and slows down, anger gets louder. The network also has a small emotion head of its own, trained with the emotional clips; for the automatic choice we use the separate reader instead, because it learns from text alone (many more sentences than there are emotional recordings) and does better on everyday language.

```bash
uv run python -m aria.emotion_text "Hai sentito anche tu quel rumore in cantina?"    # fear 0.87
```
[`src/aria/emotion_text.py`](src/aria/emotion_text.py), [`emotion.py`](src/aria/emotion.py)

## How Aria learned

### A teacher voice

To learn, Aria needs many hours of one voice reading sentences whose text we know exactly. We chose a **synthetic** teacher voice: it imitates no real person, it can read as many sentences as we want, and its license is clean. With Qwen3-TTS VoiceDesign (Apache 2.0) we drew 32 candidate voices from four descriptions, most of them asking for a native Italian speaker, screened them with Whisper and picked **"voice 7"** in blind listening tests. (The previous version used "voice 6", which turned out to have a slight foreign accent.)

Voice 7 read **18,000 sentences**: from Mozilla Common Voice (CC0), from public-domain novels in the M-AILABS dataset, from templates full of numbers, dates and prices, and **1,200 long passages** of 25–45 words, so that Aria could learn the melody of long sentences. Whisper listened to every clip and any misread one was generated again. In the end **20.9 hours** (17,248 clips) were used for training.

### Getting the clips ready

Each clip is trimmed, then **aligned**: an Italian wav2vec2 model finds where each phoneme starts and ends, and those timings are what the duration predictor learns from. Then the pitch and the loudness are measured, and an Italian **BERT** computes a vector for every word. BERT is a much bigger language model; during training Aria's text reader is asked to resemble it a little, a "linguistic teacher" that is not needed afterwards.

### Phase 1: learning to read (50,000 steps)

The network reads the phonemes and is corrected on everything at once: durations, pauses, pitch, loudness and the **sound itself**, the distance between the spectrum of its audio and the real one, measured after the synthesizer. After 50,000 steps it speaks clearly, but with a metallic sound. We also learned something: after about 10,000 steps it starts **memorizing** the pauses of the training sentences, and its pauses on new sentences get slightly worse.

### Phase 2: the GAN (30,000 steps)

To sharpen the sound we add **critics**: small networks that listen to short pieces of audio and try to tell Aria's from the real voice's. It's like a forger and an art expert who train together: the expert gets stricter, the forger gets better. Here the losses don't go down as in phase 1, because they are a contest, so the judge is the ear. Most of the metallic edge goes away.

### Phase 3: emotions (6,000 + 8,000 steps)

For the emotions we needed emotional speech in voice 7's timbre. Qwen3-TTS VoiceDesign "actresses" read about 2,500 emotional sentences; **ChatterboxVC** (MIT) turned their voices into voice 7; the emotion recognizer **emotion2vec+** kept only the ~1,100 clips where the emotion was really audible. A short fine-tuning taught Aria to act, with the text reader frozen so that it keeps reading the text as before.

The actresses carry a hint of a foreign accent, and a little of it can still be heard in some emotional readings. We tried teaching Aria *only* their acting (melody, loudness, speed) and not their pronunciation: the accent faded, but the acting faded too, and in a blind test the full version won 7 to 2. Sometimes the cleaner idea loses to the ear.

### The word reader: a big model teaching a small one

The 80 KB reader is a logistic regression over hashed words and pieces of words, trained from scratch on 5,466 labelled sentences. Labelled sentences are few, and the reader stumbled on everyday language. So we asked an open language model, **Qwen3-8B** (Apache 2.0), to write 3,000 everyday sentences (chats, emails, reviews, phone calls…) and to say which emotion each one expresses. The 2,171 where its reading matched the emotion it was asked to write became extra lessons. This is **distillation**: the big model teaches, only the small one ships. On 60 "wild" sentences written to trick it, the reader went from 85% to 92%.

## The training, in four pictures

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/training_dark.png">
  <img alt="Four training curves: the sound error falls on training and new sentences alike; the pitch error keeps falling on training sentences but stays flat on new ones; in the GAN the critic's loss falls while Aria's rises; emotion recognition jumps from 18% to about 83%." src="docs/img/training_light.png">
</picture>

1. **Phase 1 learns the sound.** The error on the sound falls quickly and then slowly, and it falls in the same way on sentences Aria never trained on: what it learns is general.
2. **…and the melody, then it memorizes.** On the pitch the two curves part ways. On training sentences the error keeps falling; on new ones it stops after about 10,000 steps. The gap between them is memorization: Aria starts learning *those* sentences by heart instead of how Italian sounds in general.
3. **The GAN is a contest.** The critic's loss falls, because it gets better at spotting Aria; for the same reason Aria's adversarial loss rises. That's not a step back: here the numbers only say who is winning the contest, and the sound, judged by ear, improves.
4. **Emotions are learned fast.** On clips it never trained on, Aria's network picks the right emotion 18% of the time at the start (chance level is 20%), 81% after only 1,500 steps and about 83% at the end; the short emotion GAN then polishes the sound without losing it.

<details>
<summary>The numbers behind the curves</summary>

| | Step | Training sentences | New sentences |
|---|---|---|---|
| Sound error (phase 1) | 2,000 | 1.11 | 1.06 |
| | 10,000 | 0.96 | 0.95 |
| | 50,000 | 0.89 | 0.88 |
| Pitch error (phase 1) | 2,000 | 0.61 | 0.60 |
| | 10,000 | 0.54 | 0.58 |
| | 50,000 | 0.33 | 0.61 |

| GAN step | Critic's loss | Aria's adversarial loss |
|---|---|---|
| 1,000 | 3.87 | 2.34 |
| 15,000 | 3.28 | 3.02 |
| 30,000 | 2.99 | 3.43 |

Emotion recognized on new clips: 18% at the start, 81% after 1,500 steps, 83% at the end.
</details>

How it sounds in the end: on sentences it never trained on, Whisper misreads 1.1% of the letters, and the 80 KB word reader picks the intended emotion 92% of the time. Every important choice (the voice, the emotions, the versions) was made with blind listening tests.

**Limitations.** One female voice, Italian only. Next to the original voice, the synthesizer leaves a slight hiss and, at times, a metallic tone. A slight foreign accent can surface in some emotional readings. Stress and open/closed vowels come from rules and dictionaries, so rare words can be wrong; they are fixed by editing a text file.

## How it compares

Aria is listed on the [Open TTS Leaderboard](https://huggingface.co/spaces/hf-audio/open_tts_leaderboard?languages=it). The maintainers ran it themselves on the three Italian test sets. A speech recognizer (Qwen3-ASR 1.7B) listens to every sentence and counts the words it hears wrong: the **WER**, word error rate. **RTFx** says how many seconds of speech come out per second of work.

| Italian test set | Sentences | WER | RTFx |
|---|---|---|---|
| MiniMax | 100 | 0.88% | 20.1 |
| ZTTS2-Eval Mini, clean | 67 | 1.90% | 19.6 |
| CV3-Eval, zero-shot | 500 | 2.47% | 23.0 |
| **Average** | **667** | **1.75%** | **20.9** |

Aria reads with `emotion="auto"`, its default, and refused no sentence. Our own run of the same pipeline came out within 0.04 points on every set.

On 10 December 2026 Aria is 6th of the 22 models in the Italian table, just ahead of Qwen3-TTS 1.7B (1.83%), a model about 300 times bigger. It is also the smallest model there: on the leaderboard's chart of model size against WER it sits on the Pareto frontier, together with Reverb-TTS and phonon-40m-it, which are 49 and 8 times bigger. On the MiniMax set alone it comes 3rd of 23. One caveat: the speeds are not comparable, because most models are timed on an H200 GPU and Aria on the server's CPU.

## Use it

You need [uv](https://docs.astral.sh/uv/). From the project folder:

```bash
uv sync                                                   # the environment and the dependencies
uv run python -m aria.speak                               # type a sentence, press enter, hear it
uv run python -m aria.speak "Ci vediamo domani alle 8?"   # a single sentence
uv run python -m aria.speak --emotion gioia "Abbiamo vinto!"     # choose the emotion (default: read from the words)
uv run python -m aria.speak --emotion "paura:0.7,tristezza:0.4"  # a blend
uv run python -m aria.speak "Ciao!" -o ciao.wav           # save instead of playing
uv run python -m aria.speak --demo                        # a few ready-made sentences
```

The first time, the model (25 MB) is downloaded from [Hugging Face](https://huggingface.co/manueldona/aria-tts) into `data/models/`; if an older Aria is there, delete `data/models/aria.safetensors` to get this one. Other knobs: `--speed`, `--pitch`, `--intensity` (how strong the emotion is), `--melody painter` with `--expressiveness`. In interactive mode they turn on the fly: `:emotion rabbia`, `:speed 0.8`, `:save`.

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

The browser demo is in [`demo/`](demo/): the model exported to ONNX (`uv run --group web python -m aria.web export`), with the phonemizer and the synthesizer rewritten in JavaScript and tested against Python.

## Rebuild it yourself

The sentence lists are in the repository ([`data/synthetic/`](data/synthetic/)), and so are the emotional sentences, the emotion reader's exams and the sentences its teacher wrote ([`data/emotion_teacher/`](data/emotion_teacher/)). The heavy steps run on a rented GPU (we used one RTX 4090 on Runpod); the light ones on a laptop.

```bash
# 1. on the laptop (already done: the results are in data/synthetic/)
uv run --group data python -m aria.synthetic common-voice     # pick Common Voice sentences
uv run --group data python -m aria.synthetic sentences        # + novels and templates
uv run --group data python -m aria.synthetic long             # + long passages
uv run python -m aria.emotion sentences                       # the emotional sentences for the actresses

# 2. on one GPU pod, the whole recipe, resumable (about 6 hours for the audio, 5 for training): voice 7
#    reads the sentences, Whisper checks them; trimming, alignment, measurements, BERT; the emotional
#    clips (actresses → ChatterboxVC → emotion2vec+) while phase 1 trains; the GAN; the emotions.
HF_REPO=USER/NAME bash scripts/pod_v4.sh                      # HF_REPO: a private dataset for a backup

# 3. the word reader, on the laptop, in seconds (scripts/emotion_teacher.py made the teacher's sentences)
uv run python -m aria.emotion_text train
```

Reading the sentences needs voice 7's fingerprint (its reference recording and description) in `data/qwen_voice/`, which is not in the repository. To experiment on a laptop with a few clips:

```bash
uv run --group data python -m aria.dataset all --folder data/trial --limit 30
uv run python -m aria.train --data data/trial --output data/runs/trial --steps 400 --batch 4 --learning-rate 1e-3
```

To run the tests: `uv run pytest`.

## A map of the repository

| Where | What |
|---|---|
| `src/aria/normalize.py`, `phonemes.py`, `stress.py`, `letters.py`, `inventory.py` | steps 1–2: from text to phonemes |
| `src/aria/model.py` | steps 3–5: the network |
| `src/aria/synth.py`, `audio.py` | step 6: the synthesizer; spectrograms and pitch |
| `src/aria/emotion_text.py`, `emotion.py` | step 7: the word reader; emotion labels and datasets |
| `src/aria/train.py`, `critics.py`, `metrics.py` | training, the GAN critics, the curves |
| `src/aria/synthetic.py`, `dataset.py`, `teacher.py`, `hub.py` | the dataset: sentences, generation, alignment, measurements, BERT, Hugging Face |
| `src/aria/speak.py`, `exam.py`, `web.py` | speaking; comparing models; the export for the browser |
| `src/aria/legacy.py` | reads files saved by the first, Italian-named versions |
| `data/synthetic/`, `data/emotion_teacher/` | the sentence lists the recipes start from |
| `demo/` | the browser demo |
| `scripts/` | the GPU-pod recipes, the voice-7 pilot, the reader's teacher |
| `tests/` | the automated tests |

## Credits and licenses

The code is released under the [MIT license](LICENSE). What we build on, all used only to build the data or to train, never shipped inside the model:

- **Qwen3-TTS** (Apache 2.0): designed and read voice 7 and the emotional "actresses".
- **ChatterboxVC** by Resemble AI (MIT): turned the actresses into voice 7.
- **emotion2vec+ large** (FunASR model license): kept only the clearly emotional clips.
- **Qwen3-8B** (Apache 2.0): wrote and labelled sentences, as the word reader's teacher.
- **Mozilla Common Voice** (CC0): most of the sentences.
- **M-AILABS Speech Dataset**: the novels' texts (public domain) and the voice of versions 1 and 2. Its copyright notice is in [src/aria/resources/mailabs_license.txt](src/aria/resources/mailabs_license.txt).
- **Italian wav2vec2** (Apache 2.0): alignment and clip checks. **Whisper small** (Apache 2.0): sentence checks and the exam. **Italian BERT** by dbmdz (MIT): the linguistic teacher.
