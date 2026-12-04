"""The "teacher" of Aria's word reader (aria.emotion_text): distillation from an open LLM.

An instruction LLM reads a sentence and says how much it sounds neutral, joyful, angry, sad or
afraid; the 80 KB reader then learns from those soft labels on many more sentences than we could
label by hand. The LLM never ships: Aria keeps only the reader, trained from scratch.

    python scripts/emotion_teacher.py score --input X.jsonl --output Y.jsonl   # probabilities per sentence
    python scripts/emotion_teacher.py write --output W.jsonl                   # new sentences, many styles

Model: Qwen/Qwen3-8B (Apache-2.0), with thinking off. Scoring is one forward pass per sentence:
the probabilities of the five answer letters A–E. Input rows are {"text": ...}; any other field
is copied to the output, which adds "p" = [neutral, joy, anger, sadness, fear].
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

MODEL = "Qwen/Qwen3-8B"
CLASSES = ["neutral", "joy", "anger", "sadness", "fear"]

SYSTEM = (
    "Sei un attento annotatore di emozioni per un sintetizzatore vocale italiano. Per ogni frase decidi "
    "con quale emozione andrebbe letta ad alta voce da chi la dice."
)
QUESTION = """Frase: «{text}»

Con quale emozione chi parla dice questa frase?
A) neutra: informazioni, domande, richieste, saluti o inviti detti con tono normale, anche con un punto esclamativo
B) gioia: felicità, entusiasmo, sollievo, affetto
C) rabbia: irritazione, indignazione, protesta, ordine brusco
D) tristezza: dispiacere, delusione, nostalgia, lutto, rassegnazione
E) paura: spavento, ansia, forte preoccupazione, panico

Rispondi con una sola lettera."""

# v2: v1 read plain narration as sad ("Fino allora aveva guardato il paesaggio" → sadness 0.96) and
# agreed with only 65% of our neutral sentences; neutral now means "no emotion IN THE VOICE"
QUESTION_V2 = """Frase: «{text}»

Con quale emozione chi parla dice questa frase ad alta voce?
A) neutra: frasi che raccontano, descrivono o informano, anche quando parlano di fatti tristi, brutti o \
spaventosi; domande, richieste, saluti o inviti detti con tono normale, anche con un punto esclamativo
B) gioia: chi parla esprime felicità, entusiasmo, sollievo o affetto
C) rabbia: chi parla esprime irritazione, indignazione o protesta, o dà un ordine brusco
D) tristezza: chi parla esprime dispiacere, delusione, nostalgia, lutto o rassegnazione
E) paura: chi parla esprime spavento, ansia, forte preoccupazione o panico

Scegli un'emozione solo se chi parla la esprime davvero, in quel momento. Rispondi con una sola lettera."""
QUESTIONS = {"v1": QUESTION, "v2": QUESTION_V2}

FEELING = {
    "neutral": "un tono normale, senza emozioni forti (anche quando saluta, invita, ringrazia o chiede qualcosa)",
    "joy": "gioia (felicità, entusiasmo, sollievo o affetto)",
    "anger": "rabbia (irritazione, indignazione o protesta)",
    "sadness": "tristezza (dispiacere, delusione, nostalgia o rassegnazione)",
    "fear": "paura (spavento, ansia o forte preoccupazione)",
}
STYLES = [
    "un messaggio in chat a un amico", "un messaggio vocale al proprio partner", "una telefonata con la mamma",
    "una email di lavoro a un collega", "una recensione di un ristorante", "un commento sotto un post sui social",
    "un dialogo in un romanzo", "una battuta in un film", "una pagina di diario", "una lettera formale",
    "una conversazione al bar", "il commento a una partita di calcio", "una chiamata al servizio clienti",
    "una discussione tra vicini di casa", "una visita dal medico", "il primo giorno in un nuovo lavoro",
    "una riunione di condominio", "un viaggio in treno", "una giornata a scuola raccontata da un ragazzo",
    "una festa di compleanno", "un trasloco", "un colloquio di lavoro", "una notte in casa da soli",
    "una lite in famiglia", "il ritorno a casa dopo un lungo viaggio", "una gara sportiva",
    "un messaggio lasciato in segreteria", "una storia raccontata ai nipoti", "un esame all'università",
    "un incontro inaspettato per strada",
]


def load(model_id: str = MODEL):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    return tok, model


def chat(tok, system: str, user: str) -> str:
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def score(rows: list[dict], tok, model, batch: int = 32, prompt: str = "v1") -> list[dict]:
    import torch

    letters = [tok.encode(x, add_special_tokens=False)[0] for x in "ABCDE"]
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["text"]))  # equal lengths, less padding
    out: list[dict | None] = [None] * len(rows)
    for start in range(0, len(order), batch):
        chunk = order[start : start + batch]
        prompts = [chat(tok, SYSTEM, QUESTIONS[prompt].format(text=rows[i]["text"])) for i in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        with torch.inference_mode():
            logits = model(**enc).logits[:, -1, letters].float()
        for i, p in zip(chunk, torch.softmax(logits, dim=-1).tolist()):
            out[i] = rows[i] | {"p": [round(x, 5) for x in p]}
        if start // batch % 50 == 0:
            print(f"   scored {min(start + batch, len(rows))}/{len(rows)}", flush=True)
    return out  # type: ignore[return-value]


def write(tok, model, per_prompt: int = 20, seed: int = 0, batch: int = 16) -> list[dict]:
    import torch

    torch.manual_seed(seed)
    jobs = [(e, s) for e in CLASSES for s in STYLES]
    random.Random(seed).shuffle(jobs)
    rows = []
    for start in range(0, len(jobs), batch):
        chunk = jobs[start : start + batch]
        prompts = [chat(tok, "Sei uno scrittore italiano attento alla lingua parlata.",
                        f"Scrivi {per_prompt} frasi diverse in italiano, una per riga, numerate. Contesto: {style}. "
                        f"Chi parla prova {FEELING[emotion]}. Frasi naturali, da 4 a 30 parole, con parole e "
                        "strutture diverse tra loro. Niente emoji, sigle o abbreviazioni.")
                   for emotion, style in chunk]  # fmt: skip
        enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        with torch.inference_mode():
            ids = model.generate(**enc, max_new_tokens=1200, do_sample=True, temperature=0.9, top_p=0.95)
        for (emotion, style), seq in zip(chunk, ids[:, enc["input_ids"].shape[1] :]):
            for line in tok.decode(seq, skip_special_tokens=True).splitlines():
                text = re.sub(r"^\s*\d+[.)]\s*", "", line).strip().strip('"«»').strip()
                if 3 <= len(text.split()) <= 35 and re.search(r"[a-zà-ù]", text):
                    rows.append({"text": text, "asked": emotion, "style": style})
        print(f"   written {len(rows)} sentences ({start + len(chunk)}/{len(jobs)} prompts)", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("score")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--prompt", choices=sorted(QUESTIONS), default="v1")
    p = sub.add_parser("write")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--per-prompt", type=int, default=20)
    for p in sub.choices.values():
        p.add_argument("--model", default=MODEL)
    args = parser.parse_args()
    tok, model = load(args.model)
    if args.command == "score":
        rows = [json.loads(x) for x in args.input.read_text(encoding="utf-8").splitlines() if x.strip()]
        rows = score(rows, tok, model, args.batch, args.prompt)
    else:
        rows = write(tok, model, args.per_prompt)
    with open(args.output, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} rows in {args.output}")


if __name__ == "__main__":
    main()
