// The page's emotion reader must give the same probabilities as Python's (aria.emotion_text).
// Cases: written by Python into test/emotion_parity.json. Run: node test/emotion.test.js
import { readFileSync } from "node:fs";
import { TextEmotion } from "../js/emotion.js";

const here = new URL(".", import.meta.url);
const meta = JSON.parse(readFileSync(new URL("../model/emotion_words.json", here), "utf-8"));
const bin = readFileSync(new URL("../model/emotion_words.bin", here));
const reader = new TextEmotion(meta, new Int8Array(bin.buffer, bin.byteOffset, bin.length));
const cases = JSON.parse(readFileSync(new URL("emotion_parity.json", here), "utf-8"));
let worst = 0, wrong = 0;
for (const { text, probs } of cases) {
  const ours = reader.probs(text);
  for (const c of Object.keys(probs)) worst = Math.max(worst, Math.abs(ours[c] - probs[c]));
  const top = (p) => Object.keys(p).reduce((a, b) => (p[a] >= p[b] ? a : b));
  if (top(ours) !== top(probs)) { wrong++; if (wrong <= 5) console.log(`✗ ${text}`, ours, probs); }
}
console.log(`${cases.length - wrong}/${cases.length} same emotion · largest probability difference ${worst.toExponential(2)}`);
process.exit(wrong || worst > 1e-4 ? 1 : 0);
