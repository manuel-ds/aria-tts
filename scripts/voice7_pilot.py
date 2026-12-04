"""Pilot "voice 7": a new designed voice (nobody cloned) that sounds native Italian.

Voice 6 was drawn from Qwen3-TTS VoiceDesign and turned out to have a foreign accent. vocina
used the same recipe and got lucky (or chose better). Here we draw many voices and judge them
on hard sentences, with two hidden anchors: voice 6 (accented) and LibriVox reader 4971
(native, used only as a yardstick for the ear, never as Aria's voice).

    python scripts/voice7_pilot.py design   --out OUT     # VoiceDesign: 4 descriptions × 8 voices
    python scripts/voice7_pilot.py clone    --out OUT     # Qwen Base: every voice reads 8 sentences
    python scripts/voice7_pilot.py score    --out OUT     # Whisper large-v3: errors + "is it Italian?"
    python scripts/voice7_pilot.py smoke    --out OUT     # the three steps on 2 voices × 2 sentences

Self-contained (no `aria` import): it runs on a bare GPU pod with qwen-tts and transformers.
Anchors: OUT/anchors/voice6.flac + voice6.txt and OUT/anchors/r4971.wav (its text is
transcribed by Whisper, the fix that made that clone work in November).
"""

from __future__ import annotations

import argparse
import json
import re
import time
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

DESIGN_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"  # Apache-2.0
BASE_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"  # Apache-2.0
WHISPER = "openai/whisper-large-v3"  # MIT
SEEDS_PER_DESCRIPTION = 8

# Written for Aria (inspired by vocina's idea of describing the voice in Italian, not copied).
DESCRIPTIONS = {
    "it_lettrice": (
        "Una donna italiana di circa trentacinque anni, madrelingua, con una voce chiara e calda dal timbro medio. "
        "Parla un italiano standard, senza inflessioni regionali né straniere, con una dizione pulita e un ritmo "
        "tranquillo, come una brava lettrice di audiolibri."
    ),
    "it_radio": (
        "Voce femminile italiana di una giovane donna adulta, naturale e sorridente, come una conduttrice radiofonica "
        "nata e cresciuta in Italia. Intonazione viva e musicale, pronuncia italiana perfetta, ritmo scorrevole."
    ),
    "en_native": (
        "A native Italian woman in her thirties, born and raised in Italy, speaking standard Italian with flawless "
        "native pronunciation and natural Italian intonation. Warm, clear, mid-pitched voice, calm and friendly, "
        "like a professional audiobook narrator."
    ),
    # the control: the exact description voice 6 came from (is the accent the description, or the draw?)
    "en_voice6": (
        "A gentle, sweet female voice, warm and natural, speaking clearly and fluently at a relaxed pace, "
        "like a native speaker."
    ),
}

# The sentence every designed voice reads as its reference (the same as voice 6's: a fair start).
REFERENCE_TEXT = (
    "Ciao! Oggi è una bella giornata: alle dieci e mezza vado al mercato, poi chiamo mia sorella e le racconto "
    "tutto. Stasera, se non piove, andiamo a mangiare una pizza vicino al lago."
)

# Hard on purpose: two long sentences (Aria never trained on more than 22 words), open vowels,
# a question, double consonants, an exclamation, a story, a short one.
SENTENCES = {
    "lunga1": "Quando finalmente arrivammo in cima alla collina, il sole stava già tramontando dietro le montagne, "
    "e per qualche minuto restammo in silenzio a guardare le luci del paese che si accendevano una dopo l'altra.",
    "lunga2": "Se domani mattina il treno delle otto è di nuovo in ritardo, ti chiamo appena arrivo in stazione e ci "
    "vediamo direttamente al bar sotto l'ufficio, così facciamo colazione insieme prima della riunione.",
    "vocali": "Otto bambini hanno mangiato una pesca bella e matura, poi sono tornati a casa contenti e pieni di sole.",
    "domanda": "Scusi, sa dirmi a che ora chiude la farmacia qui all'angolo? Non vorrei arrivare troppo tardi.",
    "doppie": "Anna ha messo la pasta nella pentola, ma l'acqua non bolle ancora: ci vorranno ancora dieci minuti.",
    "esclama": "Che bella sorpresa, non me l'aspettavo davvero! Grazie di cuore, siete stati fantastici.",
    "racconto": "Il vecchio pescatore guardò il mare in silenzio, poi sorrise e disse che il vento, quella sera, "
    "avrebbe portato la pioggia.",
    "breve": "Il gatto dorme sul divano.",
}


def mono(wave) -> np.ndarray:
    w = np.asarray(wave, dtype=np.float32).squeeze()
    return w.mean(axis=-1) if w.ndim > 1 else w


def comparable(text: str) -> str:
    """Lower case, no accents or punctuation, single spaces: what we compare letters on."""
    text = unicodedata.normalize("NFD", text.lower().replace("’", "'"))
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())


def edit_distance(a, b) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def errors(heard: str, text: str) -> dict:
    h, t = comparable(heard), comparable(text)
    return {"letters": edit_distance(t, h) / max(len(t), 1), "words": edit_distance(t.split(), h.split())}


# ---------------------------------------------------------------------------------------


def design(out: Path, descriptions: dict[str, str], seeds: int) -> None:
    from qwen_tts import Qwen3TTSModel

    refs = out / "refs"
    refs.mkdir(parents=True, exist_ok=True)
    model = Qwen3TTSModel.from_pretrained(DESIGN_MODEL, device_map="cuda:0", dtype=torch.bfloat16)
    info = json.loads((out / "voices.json").read_text()) if (out / "voices.json").exists() else {}
    for k, (name, description) in enumerate(descriptions.items()):
        todo = [i for i in range(seeds) if f"{name}_{i}" not in info]
        if not todo:
            continue
        torch.manual_seed(1000 + k)  # one draw of a whole batch: every element is a different voice
        waves, sr = model.generate_voice_design(text=[REFERENCE_TEXT] * seeds, language=["Italian"] * seeds,
                                                instruct=[description] * seeds)  # fmt: skip
        for i, w in enumerate(waves):
            voice = f"{name}_{i}"
            sf.write(refs / f"{voice}.flac", mono(w), sr)
            info[voice] = {"kind": "designed", "description": name, "draw": f"seed {1000 + k}, element {i}",
                           "reference": f"refs/{voice}.flac", "reference_text": REFERENCE_TEXT}  # fmt: skip
        (out / "voices.json").write_text(json.dumps(info, indent=1, ensure_ascii=False))
        print(f"design: {name} ×{seeds} done", flush=True)


def add_anchors(out: Path, listener) -> None:
    info = json.loads((out / "voices.json").read_text()) if (out / "voices.json").exists() else {}
    anchors = out / "anchors"
    if "anchor_voice6" not in info:
        info["anchor_voice6"] = {"kind": "anchor", "description": "voice 6 (Aria today: foreign accent)",
                                 "reference": "anchors/voice6.flac",
                                 "reference_text": (anchors / "voice6.txt").read_text().strip()}  # fmt: skip
    if "anchor_4971" not in info:
        w, sr = sf.read(anchors / "r4971.wav")
        text = listener.transcribe([mono(w)], sr)[0].strip()
        info["anchor_4971"] = {"kind": "anchor", "description": "LibriVox reader 4971 (native, yardstick only)",
                               "reference": "anchors/r4971.wav", "reference_text": text}  # fmt: skip
    (out / "voices.json").write_text(json.dumps(info, indent=1, ensure_ascii=False))


def clone(out: Path, sentences: dict[str, str]) -> None:
    from qwen_tts import Qwen3TTSModel

    info = json.loads((out / "voices.json").read_text())
    model = Qwen3TTSModel.from_pretrained(BASE_MODEL, device_map="cuda:0", dtype=torch.bfloat16)
    ids, texts = list(sentences), list(sentences.values())
    t0 = time.time()
    for n, (voice, v) in enumerate(info.items()):
        folder = out / "clips" / voice
        if all((folder / f"{s}.flac").exists() for s in ids):
            continue
        folder.mkdir(parents=True, exist_ok=True)
        ref, sr = sf.read(out / v["reference"])
        prompt = model.create_voice_clone_prompt(ref_audio=(mono(ref), sr), ref_text=v["reference_text"])
        torch.manual_seed(0)
        waves, sr = model.generate_voice_clone(text=texts, language=["Italian"] * len(texts), voice_clone_prompt=prompt)
        for s, w in zip(ids, waves):
            sf.write(folder / f"{s}.flac", mono(w), sr)
        print(f"clone: {n + 1}/{len(info)} {voice} ({(time.time() - t0) / 60:.1f} min)", flush=True)


class Listener:
    """Whisper large-v3: the transcription, and how sure it is that the language is Italian."""

    def __init__(self):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.processor = WhisperProcessor.from_pretrained(WHISPER)
        self.asr = WhisperForConditionalGeneration.from_pretrained(WHISPER, torch_dtype=torch.float16).to("cuda").eval()
        lang = self.asr.generation_config.lang_to_id
        self.lang_ids = torch.tensor(list(lang.values()), device="cuda")
        self.it = list(lang).index("<|it|>")

    def features(self, waves, sr):
        import torchaudio

        to16 = [torchaudio.functional.resample(torch.from_numpy(mono(w)), sr, 16000).numpy() for w in waves]
        feats = self.processor(to16, sampling_rate=16000, return_tensors="pt").input_features
        return feats.to("cuda", torch.float16)

    @torch.inference_mode()
    def transcribe(self, waves, sr) -> list[str]:
        ids = self.asr.generate(self.features(waves, sr), language="it", task="transcribe")
        return self.processor.batch_decode(ids, skip_special_tokens=True)

    @torch.inference_mode()
    def italian(self, waves, sr) -> list[float]:
        """P(language = Italian) from Whisper's first decoding step (its language guess)."""
        feats = self.features(waves, sr)
        start = torch.full((len(waves), 1), self.asr.generation_config.decoder_start_token_id, device="cuda")
        logits = self.asr(input_features=feats, decoder_input_ids=start).logits[:, -1].float()
        p = logits[:, self.lang_ids].softmax(-1)
        return p[:, self.it].tolist()


def score(out: Path, sentences: dict[str, str], listener=None) -> None:
    listener = listener or Listener()
    info = json.loads((out / "voices.json").read_text())
    rows = []
    for voice, v in info.items():
        ref, sr = sf.read(out / v["reference"])
        heard = listener.transcribe([ref], sr)[0]
        v["reference_heard"] = heard
        v["reference_letters"] = round(errors(heard, v["reference_text"])["letters"], 4)
        ids = [s for s in sentences if (out / "clips" / voice / f"{s}.flac").exists()]
        waves = [sf.read(out / "clips" / voice / f"{s}.flac")[0] for s in ids]
        if not waves:
            continue
        sr = sf.info(out / "clips" / voice / f"{ids[0]}.flac").samplerate
        heard = listener.transcribe(waves, sr)
        italian = listener.italian(waves, sr)
        for s, w, h, p in zip(ids, waves, heard, italian):
            e = errors(h, sentences[s])
            rows.append({"voice": voice, "sentence": s, "heard": h.strip(), "letters": round(e["letters"], 4),
                         "words_wrong": e["words"], "p_italian": round(p, 5), "seconds": round(len(w) / sr, 2)})  # fmt: skip
    (out / "voices.json").write_text(json.dumps(info, indent=1, ensure_ascii=False))
    with open(out / "scores.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"score: {len(rows)} clips scored", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=["design", "clone", "score", "all", "smoke"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    if args.step == "smoke":  # everything, tiny: 1 description × 2 voices, 2 sentences, plus the anchors
        descriptions, seeds = {"en_native": DESCRIPTIONS["en_native"]}, 2
        sentences = {k: SENTENCES[k] for k in ("breve", "vocali")}
    else:
        descriptions, seeds, sentences = DESCRIPTIONS, SEEDS_PER_DESCRIPTION, SENTENCES
    if args.step in ("design", "all", "smoke"):
        design(out, descriptions, seeds)
    listener = None
    if args.step in ("clone", "all", "smoke"):
        listener = Listener()
        add_anchors(out, listener)
        del listener
        listener = None
        torch.cuda.empty_cache()
        clone(out, sentences)
    if args.step in ("score", "all", "smoke"):
        score(out, sentences, listener)
    (out / f"DONE_{args.step}").write_text(time.strftime("%H:%M:%S"))


if __name__ == "__main__":
    main()
