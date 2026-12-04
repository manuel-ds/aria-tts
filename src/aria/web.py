"""Aria in the browser: the network as four small ONNX graphs, plus what the page needs to know.

    uv run --group web python -m aria.web export --output demo/model

The page does the rest in JavaScript: text → phonemes, the durations and the expansion to
frames between the graphs, and the synthesizer.

  text.onnx       symbols, stresses, long_flags [1, N]  → h [1, N, C], log_durations, pause_logit [1, N]
  prosody.onnx    h_frame [1, T, C]                     → a_frame [1, T, C], prosody [1, T, 3]
  painter.onnx    x [1, T], t [1], a_frame [1, T, C]    → arrows [1, T]   (one step of the melody painter)
  envelopes.onnx  a_frame [1, T, C], prosody [1, T, 3]  → cep_a, cep_r [1, T, n_cep], click [1, T, n_click]
  aria.web.json   the configuration, the symbol table and the pause symbols
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from aria.emotion import AXES, EMOTION_CLASSES
from aria.model import PAUSES, SYMBOLS, Voice, encode


class _Text(nn.Module):
    def __init__(self, m: Voice):
        super().__init__()
        self.m = m

    def forward(self, symbols, stresses, long_flags):
        h, log_durations, mask = self.m.read(symbols, stresses, long_flags)
        return h, log_durations, self.m.pause_logit(h, mask)


class _TextEmo(nn.Module):
    def __init__(self, m: Voice):
        super().__init__()
        self.m = m

    def forward(self, symbols, stresses, long_flags, emotion):
        h, log_durations, mask, _, logits, cond = self.m.read(symbols, stresses, long_flags, emotion=emotion, details=True)
        probs = F.softmax(logits, dim=-1)
        return h, log_durations, self.m.pause_logit(h, mask, cond), probs


class _Prosody(nn.Module):
    def __init__(self, m: Voice):
        super().__init__()
        self.m = m

    def forward(self, h_frame):
        return self.m.prosody(h_frame, torch.ones_like(h_frame[..., 0], dtype=torch.bool))


class _ProsodyEmo(nn.Module):
    def __init__(self, m: Voice):
        super().__init__()
        self.m = m

    def forward(self, h_frame, emotion):
        cond = self.m.encode_emotion(emotion)
        return self.m.prosody(h_frame, torch.ones_like(h_frame[..., 0], dtype=torch.bool), cond)


class _Painter(nn.Module):
    def __init__(self, m: Voice):
        super().__init__()
        self.m = m

    def forward(self, x, t, a_frame):
        return self.m.painter(x, t, a_frame)


class _PainterEmo(nn.Module):
    def __init__(self, m: Voice):
        super().__init__()
        self.m = m

    def forward(self, x, t, a_frame, emotion):
        cond = self.m.encode_emotion(emotion)
        return self.m.painter(x, t, a_frame, cond)


class _Envelopes(nn.Module):
    def __init__(self, m: Voice):
        super().__init__()
        self.m = m

    def forward(self, a_frame, prosody):
        cep_a, cep_r, click = self.m.envelopes(a_frame, prosody, torch.ones_like(a_frame[..., 0], dtype=torch.bool))
        return cep_a, cep_r, click


class _EnvelopesEmo(nn.Module):
    def __init__(self, m: Voice):
        super().__init__()
        self.m = m

    def forward(self, a_frame, prosody, emotion):
        cond = self.m.encode_emotion(emotion)
        cep_a, cep_r, click = self.m.envelopes(a_frame, prosody, torch.ones_like(a_frame[..., 0], dtype=torch.bool), cond)
        return cep_a, cep_r, click


def _example(model: Voice, n_frames: int = 40):
    s, a, l = (torch.tensor([v]) for v in encode(["|", "tʃ", "ˈa", "o", ",", "k", "ˈo", "m", "e", "|"]))
    h = torch.randn(1, n_frames, model.c.width)
    return (s, a, l), h


def export(model: Voice, output: Path, quantize: bool = False) -> None:
    """Writes the four graphs and aria.web.json into `output`.
    With `quantize=True`, applies per-channel dynamic QUInt8 quantization (~7 MB total)."""
    if not model.c.click or model.painter is None:
        raise SystemExit("the web demo expects a model with the click shape and the melody painter (like Aria)")
    output.mkdir(parents=True, exist_ok=True)
    model = model.eval()
    (s, a, l), h = _example(model)
    x, t = torch.zeros(1, h.shape[1]), torch.zeros(1)
    prosody = torch.zeros(1, h.shape[1], 3)
    film = bool(model.c.emotion and model.c.emotion_film)
    if film:
        e = torch.zeros(1, model.c.emotion)
        graphs = [
            ("text", _TextEmo(model), (s, a, l, e), ["symbols", "stresses", "long_flags", "emotion"],
             ["h", "log_durations", "pause_logit", "emotion_probs"], "n"),
            ("prosody", _ProsodyEmo(model), (h, e), ["h_frame", "emotion"], ["a_frame", "prosody"], "t"),
            ("painter", _PainterEmo(model), (x, t, h, e), ["x", "t", "a_frame", "emotion"], ["arrows"], "t"),
            ("envelopes", _EnvelopesEmo(model), (h, prosody, e), ["a_frame", "prosody", "emotion"],
             ["cep_a", "cep_r", "click"], "t"),
        ]  # fmt: skip
    else:
        graphs = [
            ("text", _Text(model), (s, a, l), ["symbols", "stresses", "long_flags"], ["h", "log_durations", "pause_logit"], "n"),
            ("prosody", _Prosody(model), (h,), ["h_frame"], ["a_frame", "prosody"], "t"),
            ("painter", _Painter(model), (x, t, h), ["x", "t", "a_frame"], ["arrows"], "t"),
            ("envelopes", _Envelopes(model), (h, prosody), ["a_frame", "prosody"], ["cep_a", "cep_r", "click"], "t"),
        ]  # fmt: skip
    static_tensors = {"t", "emotion", "emotion_probs"}
    for name, module, inputs, input_names, output_names, length in graphs:
        axes = {k: {1: length} for k in input_names + output_names if k not in static_tensors}
        target = output / f"{name}.onnx"
        raw = output / f".{name}.fp32.onnx" if quantize else target
        with torch.no_grad():
            torch.onnx.export(module, inputs, raw, input_names=input_names,
                              output_names=output_names, dynamic_axes=axes, opset_version=18, dynamo=False)  # fmt: skip
        if quantize:
            from onnxruntime.quantization import QuantType, quantize_dynamic

            quantize_dynamic(
                model_input=str(raw),
                model_output=str(target),
                op_types_to_quantize=["MatMul", "Gemm", "Conv"],
                weight_type=QuantType.QUInt8,
                per_channel=True,
                reduce_range=False,
            )
            raw.unlink(missing_ok=True)
    c = model.c
    info = {
        "sr": c.sr, "n_cep": c.n_cep, "n_click": c.click, "width": c.width, "free_noise": c.free_noise,
        "log_f0_mean": c.log_f0_mean, "log_f0_std": c.log_f0_std,
        "symbols": SYMBOLS, "pauses": sorted(PAUSES),
        "quantized": "int8" if quantize else "fp32",
    }  # fmt: skip
    if film:
        info.update({
            "emotion": c.emotion,
            "emotion_film": True,
            "emotion_axes": list(AXES),
            "emotion_classes": list(EMOTION_CLASSES),
        })
    (output / "aria.web.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    write_lexicon(output / "lexicon.json")
    # the emotion-from-words reader (aria.emotion_text), for the "auto" emotion in the page
    from aria.emotion_text import META, WEIGHTS

    for f in (WEIGHTS, META):
        (output / f.name).write_bytes(f.read_bytes())


def write_lexicon(path: Path) -> None:
    """The dictionaries of src/aria/resources for the page's phonemizer (demo/js/text.js):
    the same files as Python, so there is a single source of truth."""
    from aria.normalize import FOREIGN_WORDS
    from aria.stress import dictionary, imperatives, verbs

    lexicon = {"stress": dictionary(), "imperatives": imperatives(), "foreign": sorted(FOREIGN_WORDS.items()),
               "verbs": sorted(verbs())}  # fmt: skip
    path.write_text(json.dumps(lexicon, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def write_parity_cases(path: Path, count: int = 3000, seed: int = 0) -> None:
    """Sentences with the phonemes Python gives them, to check that the page's phonemizer gives
    the same (demo/test/text.test.js): Common Voice and book sentences, templates with numbers,
    the demo and the exam sentences."""
    import random

    from aria.exam import modern_sentences, test_sentences
    from aria.speak import demo_sentences, model_phonemes
    from aria.synthetic import FOLDER, read_jsonl, template_sentences

    texts = [r["text"] for r in read_jsonl(FOLDER / "sentences.jsonl")]
    texts = random.Random(seed).sample(texts, min(count, len(texts))) if texts else []
    texts += template_sentences(300, seed=7) + demo_sentences()
    texts += [f["text"] for f in modern_sentences() + test_sentences()]
    cases = [{"text": t, "phonemes": model_phonemes(t)} for t in texts]
    path.write_text(json.dumps(cases, ensure_ascii=False), encoding="utf-8")
    print(f"{len(cases)} sentences with their phonemes in {path}")


def check(model: Voice, folder: Path, sentences: list[str]) -> float:
    """Runs the ONNX graphs with onnxruntime on real sentences and compares them with PyTorch.
    Returns the largest difference found (in any output)."""
    import onnxruntime as ort

    from aria.speak import model_phonemes

    run = {name: ort.InferenceSession(str(folder / f"{name}.onnx")) for name in ("text", "prosody", "painter", "envelopes")}
    worst = 0.0

    def compare(ours, theirs):
        nonlocal worst
        for o, t in zip(ours, theirs):
            worst = max(worst, float(np.abs(o.detach().numpy() - t).max()))

    model = model.eval()
    film = bool(model.c.emotion and model.c.emotion_film)
    test_emos = (
        [torch.zeros(1, model.c.emotion), torch.tensor([[0.0, 1.0, 0.0, 0.0]]), torch.tensor([[0.0, 0.0, 0.7, 0.4]])]
        if film else [None]
    )
    from aria.model import expand

    with torch.no_grad():
        for sentence in sentences:
            s, a, l = (torch.tensor([v]) for v in encode(model_phonemes(sentence)))
            for emo in test_emos:
                if film:
                    h, log_d, mask, _, logits, cond = model.read(s, a, l, emotion=emo, details=True)
                    ours = (h, log_d, model.pause_logit(h, mask, cond), F.softmax(logits, dim=-1))
                    e_np = emo.numpy()
                    theirs = run["text"].run(None, {"symbols": s.numpy(), "stresses": a.numpy(), "long_flags": l.numpy(), "emotion": e_np})
                    compare(ours, theirs)
                    h_frame, frame_mask = expand(h, model.predicted_durations(s, h, log_d, mask, cond=cond))
                    a_frame, prosody = model.prosody(h_frame, frame_mask, cond)
                    compare((a_frame, prosody), run["prosody"].run(None, {"h_frame": h_frame.numpy(), "emotion": e_np}))
                    x, t = torch.randn(1, h_frame.shape[1]), torch.tensor([0.5])
                    compare((model.painter(x, t, a_frame, cond),),
                            run["painter"].run(None, {"x": x.numpy(), "t": t.numpy(), "a_frame": a_frame.numpy(), "emotion": e_np}))  # fmt: skip
                    p = torch.stack([prosody[..., 0], (prosody[..., 1] > 0).float(), prosody[..., 2]], dim=-1)
                    compare(model.envelopes(a_frame, p, frame_mask, cond),
                            run["envelopes"].run(None, {"a_frame": a_frame.numpy(), "prosody": p.numpy(), "emotion": e_np}))  # fmt: skip
                else:
                    h, log_d, mask = model.read(s, a, l)
                    ours = (h, log_d, model.pause_logit(h, mask))
                    theirs = run["text"].run(None, {"symbols": s.numpy(), "stresses": a.numpy(), "long_flags": l.numpy()})
                    compare(ours, theirs)
                    h_frame, frame_mask = expand(h, model.predicted_durations(s, h, log_d, mask))
                    a_frame, prosody = model.prosody(h_frame, frame_mask)
                    compare((a_frame, prosody), run["prosody"].run(None, {"h_frame": h_frame.numpy()}))
                    x, t = torch.randn(1, h_frame.shape[1]), torch.tensor([0.5])
                    compare((model.painter(x, t, a_frame),),
                            run["painter"].run(None, {"x": x.numpy(), "t": t.numpy(), "a_frame": a_frame.numpy()}))  # fmt: skip
                    p = torch.stack([prosody[..., 0], (prosody[..., 1] > 0).float(), prosody[..., 2]], dim=-1)
                    compare(model.envelopes(a_frame, p, frame_mask),
                            run["envelopes"].run(None, {"a_frame": a_frame.numpy(), "prosody": p.numpy()}))  # fmt: skip
    return worst


def main() -> None:
    from aria.speak import default_model
    from aria.train import load

    parser = argparse.ArgumentParser(prog="python -m aria.web", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("export", help="write the ONNX graphs for the browser demo")
    p.add_argument("--model", type=Path, help="a saved model (default: Aria)")
    p.add_argument("--output", type=Path, default=Path("demo/model"))
    p.add_argument("--quantize", action="store_true", help="apply per-channel dynamic int8 quantization (~7 MB)")
    p = sub.add_parser("lexicon", help="only the dictionaries for the page's phonemizer")
    p.add_argument("--output", type=Path, default=Path("demo/model/lexicon.json"))
    p = sub.add_parser("parity", help="sentences + Python's phonemes, to test the page's phonemizer")
    p.add_argument("--output", type=Path, default=Path("demo/test/parity.json"))
    p.add_argument("--count", type=int, default=3000)
    args = parser.parse_args()
    if args.command == "lexicon":
        write_lexicon(args.output)
        return
    if args.command == "parity":
        write_parity_cases(args.output, args.count)
        return
    model = load(args.model or default_model())
    export(model, args.output, quantize=args.quantize)
    sentences = ["Ciao!", "Ci vediamo domani alle 8?", "Il gatto si è addormentato sul divano, proprio sopra il mio maglione."]
    print(f"exported to {args.output} ({'int8' if args.quantize else 'fp32'}) · largest difference from PyTorch: {check(model, args.output, sentences):.2e}")
    total = sum(f.stat().st_size for f in args.output.iterdir() if f.is_file())
    for f in sorted(args.output.iterdir()):
        print(f"   {f.name:16s} {f.stat().st_size / 1e6:6.2f} MB")
    print(f"   {'TOTAL':16s} {total / 1e6:6.2f} MB")


if __name__ == "__main__":
    main()
