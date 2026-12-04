// The emotion of a sentence read from its words: the same recipe as src/aria/emotion_text.py
// (a tiny linear classifier like fastText: words, word pairs and 3–5-letter pieces of words,
// hashed into 2 × 8192 buckets, 1 + log(count), each half scaled to length 1, then softmax).

const TOKEN = /[\p{L}\p{N}]+|[!?]/gu; // Python: [^\W_]+ (letters and digits) or ! or ?
const utf8 = new TextEncoder();

function fnv1a(text) {
  let h = 0x811c9dc5;
  for (const b of utf8.encode(text)) h = Math.imul(h ^ b, 0x01000193) >>> 0;
  return h >>> 0;
}

export function words(text) {
  return text.normalize("NFC").toLowerCase().replaceAll("’", "'").match(TOKEN) || [];
}

export function features(text, half) {
  const ws = words(text);
  const parts = [new Map(), new Map()];
  const add = (part, k) => part.set(k, (part.get(k) || 0) + 1);
  ws.forEach((w, i) => {
    add(parts[0], fnv1a(`w:${w}`) % half);
    if (i) add(parts[0], fnv1a(`b:${ws[i - 1]} ${w}`) % half);
    if (w === "!" || w === "?") return;
    const padded = Array.from(` ${w} `); // code points, as Python indexes strings
    for (const n of [3, 4, 5]) {
      for (let j = 0; j + n <= padded.length; j++) add(parts[1], half + (fnv1a("c:" + padded.slice(j, j + n).join("")) % half));
    }
  });
  const out = new Map();
  for (const part of parts) {
    let norm = 0;
    const values = [...part].map(([k, c]) => [k, 1 + Math.log(c)]);
    for (const [, v] of values) norm += v * v;
    norm = Math.sqrt(norm) || 1;
    for (const [k, v] of values) out.set(k, v / norm);
  }
  return out;
}

export class TextEmotion {
  static async load(base = "model/") {
    const [meta, bin] = await Promise.all([
      fetch(base + "emotion_words.json").then((r) => { if (!r.ok) throw new Error("emotion_words.json"); return r.json(); }),
      fetch(base + "emotion_words.bin").then((r) => { if (!r.ok) throw new Error("emotion_words.bin"); return r.arrayBuffer(); }),
    ]);
    return new TextEmotion(meta, new Int8Array(bin));
  }

  constructor(meta, weights) {
    this.half = meta.half;
    this.classes = meta.classes;
    this.scales = meta.scales;
    this.bias = meta.bias;
    this.w = weights; // [2·half, classes] int8, scaled per class
  }

  // { neutral, joy, anger, sadness, fear } → probabilities
  probs(text) {
    const C = this.classes.length;
    const z = this.bias.slice();
    for (const [k, v] of features(text, this.half)) {
      for (let c = 0; c < C; c++) z[c] += v * this.w[k * C + c] * this.scales[c];
    }
    const top = Math.max(...z);
    const e = z.map((x) => Math.exp(x - top));
    const sum = e.reduce((a, b) => a + b, 0);
    return Object.fromEntries(this.classes.map((c, i) => [c, e[i] / sum]));
  }

  // the emotion for the model: [joy, anger, sadness, fear], each the class probability
  vector(text) {
    const p = this.probs(text);
    return ["joy", "anger", "sadness", "fear"].map((c) => p[c]);
  }
}
