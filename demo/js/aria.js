// Aria in the browser: the same steps as Voice.speak in src/aria/model.py.
//
//   text ─► normalize ─► phonemes (text.js) ─► text.onnx ─► durations ─► prosody.onnx
//        ─► [painter.onnx] ─► envelopes.onnx ─► DDSP synthesizer (synth.js) ─► 24 kHz audio
//
// Exposes intermediate signals (normalized text, phonemes, durations, F0, voiced, cepA, cepR,
// comb, noise) so the web app can visualize every stage of how Aria speaks in real time.

import { modelPhonemes, normalizeText, setLexicon } from "./text.js?v=3";
import { rng, synthesize } from "./synth.js?v=3";
import { TextEmotion } from "./emotion.js?v=1";

export const EMOTION_VECTORS = {
  auto: null,
  neutral: [0, 0, 0, 0],
  joy: [1, 0, 0, 0],
  anger: [0, 1, 0, 0],
  sadness: [0, 0, 1, 0],
  fear: [0, 0, 0, 1],
};

const CLAUSE_BREAK_RE = /\s+(?:quando|mentre|perché|poiché|finché|ma|eppure|però|quindi|allora|e\s+(?:il|la|lo|i|gli|le|l'|un|uno|una|un'|in|non|poi|così|subito|ora|adesso|intanto))\b/giu;

export function splitSentences(text) {
  const parts = text.replace(/\s+/gu, " ").trim().split(/(?<=[.!?…])\s+/u);
  const kept = parts.map((p) => p.trim()).filter((p) => /[\p{L}\p{N}]/u.test(p));
  return kept.length ? kept : (text.trim() ? [text.trim()] : []);
}

export function addClauseBreaths(sentence, minWords = 12) {
  return sentence.split(",").map((part) => {
    const words = part.trim().split(/\s+/).filter(Boolean);
    if (words.length < minWords) return part;
    const mid = part.length / 2;
    let bestPos = -1, bestDist = Infinity;
    for (const m of part.matchAll(CLAUSE_BREAK_RE)) {
      const pos = m.index;
      const leftW = part.slice(0, pos).trim().split(/\s+/).filter(Boolean).length;
      const rightW = part.slice(pos).trim().split(/\s+/).filter(Boolean).length;
      if (leftW >= 4 && rightW >= 4) {
        const dist = Math.abs(pos - mid);
        if (dist < bestDist) { bestDist = dist; bestPos = pos; }
      }
    }
    return bestPos >= 0 ? part.slice(0, bestPos) + "," + part.slice(bestPos) : part;
  }).join(",");
}

function concatFloat32(arrays) {
  const total = arrays.reduce((s, a) => s + a.length, 0);
  const out = new Float32Array(total);
  let off = 0;
  for (const a of arrays) { out.set(a, off); off += a.length; }
  return out;
}

function cfgBlend(u, c, scale) {
  const out = new Float32Array(u.length);
  for (let i = 0; i < u.length; i++) out[i] = u[i] + scale * (c[i] - u[i]);
  return out;
}

export class Aria {
  static async load(base = "model/") {
    const get = (name) => fetch(base + name).then((r) => {
      if (!r.ok) throw new Error(`${name}: ${r.status}`);
      return r;
    });
    const [info, lexicon, textEmotion] = await Promise.all([
      get("aria.web.json").then((r) => r.json()),
      get("lexicon.json").then((r) => r.json()),
      TextEmotion.load(base).catch(() => null), // the word reader (80 KB); without it, the network's own guess
    ]);
    setLexicon(lexicon);
    const names = ["text", "prosody", "painter", "envelopes"];
    const sessions = await Promise.all(
      names.map((n) => ort.InferenceSession.create(base + `${n}.onnx`, { executionProviders: ["wasm"] })),
    );
    return new Aria(info, Object.fromEntries(names.map((n, i) => [n, sessions[i]])), textEmotion);
  }

  constructor(info, sessions, textEmotion = null) {
    this.info = info;
    this.s = sessions;
    this.textEmotion = textEmotion;
    this.index = Object.fromEntries(info.symbols.map((s, i) => [s, i]));
    this.pauses = new Set(info.pauses);
    this.hasEmotions = Boolean(info.emotion && info.emotion > 0);
    this.hasFilmEmotions = Boolean(this.hasEmotions && info.emotion_film);
  }

  encode(phonemes) {
    const n = phonemes.length;
    const symbols = new BigInt64Array(n), stresses = new BigInt64Array(n), longs = new BigInt64Array(n);
    phonemes.forEach((p, i) => {
      const bare = p.replace("ˈ", "").replace("ː", "");
      if (!(bare in this.index)) throw new Error(`fonema sconosciuto: ${p}`);
      symbols[i] = BigInt(this.index[bare]);
      stresses[i] = p.startsWith("ˈ") ? 1n : 0n;
      longs[i] = p.endsWith("ː") ? 1n : 0n;
    });
    return { symbols, stresses, longs, n };
  }

  async speak(text, opts = {}) {
    const t0 = performance.now();
    const { speed = 1 } = opts;
    const normalized = normalizeText(text);
    const sentences = splitSentences(normalized);
    if (!sentences.length) throw new Error("nessun suono da pronunciare");

    const step = Math.round(this.info.sr / 100);
    const gapFrames = Math.max(12, Math.round(38 / speed)); // ~380 ms breath between sentences
    const gapSamples = gapFrames * step;
    const quietCep = new Float32Array(this.info.n_cep);
    quietCep[0] = -12;

    const waves = [], combs = [], noises = [];
    const allPhonemes = [], allDurations = [], allF0 = [], allVoiced = [], allCepA = [], allCepR = [];
    let msPhonemes = 0, msNetwork = 0, msSynth = 0, lastEmotionInfo = null;
    const emotionTimeline = []; // per sentence: { start, end (frames), vector } — the emotion can change mid-text
    let framePos = 0;

    for (let i = 0; i < sentences.length; i++) {
      const chunkText = addClauseBreaths(sentences[i]);
      const chunkOpts = { ...opts, seed: (opts.seed || 0) + i, emotionText: sentences[i] };
      const r = await this._speakChunk(chunkText, chunkOpts);
      msPhonemes += r.ms.phonemes;
      msNetwork += r.ms.network;
      msSynth += r.ms.synth;
      lastEmotionInfo = r.emotionInfo;
      const chunkFrames = r.durations.reduce((a, b) => a + b, 0);
      emotionTimeline.push({ start: framePos, end: framePos + chunkFrames, vector: r.emotionInfo ? r.emotionInfo.vector : null });
      framePos += chunkFrames + (i + 1 < sentences.length ? gapFrames : 0);

      waves.push(r.wave);
      combs.push(r.comb);
      noises.push(r.noise);
      allPhonemes.push(...r.phonemes);
      allDurations.push(...r.durations);
      allF0.push(...r.f0);
      for (let k = 0; k < r.voiced.length; k++) allVoiced.push(r.voiced[k]);
      allCepA.push(...r.cepA);
      allCepR.push(...r.cepR);

      if (i + 1 < sentences.length) {
        const silence = new Float32Array(gapSamples);
        waves.push(silence);
        combs.push(silence);
        noises.push(silence);
        allPhonemes.push("|");
        allDurations.push(gapFrames);
        const holdF0 = r.f0.length ? r.f0[r.f0.length - 1] : 200;
        for (let k = 0; k < gapFrames; k++) {
          allF0.push(holdF0);
          allVoiced.push(0);
          allCepA.push(quietCep);
          allCepR.push(quietCep);
        }
      }
    }

    const wave = concatFloat32(waves);
    const comb = concatFloat32(combs);
    const noise = concatFloat32(noises);
    const voiced = Float32Array.from(allVoiced);

    let peak = 1e-6;
    for (let i = 0; i < wave.length; i++) peak = Math.max(peak, Math.abs(wave[i]));
    // Preserve natural emotional loudness contrast (anger louder, sadness softer) with a safety limiter
    const gain = this.hasFilmEmotions ? Math.min(1.85, 0.92 / peak) : 0.9 / peak;
    for (let i = 0; i < wave.length; i++) {
      wave[i] *= gain;
      comb[i] *= gain;
      noise[i] *= gain;
    }
    const t1 = performance.now();
    return {
      text,
      normalized,
      wave,
      comb,
      noise,
      sr: this.info.sr,
      phonemes: allPhonemes,
      durations: allDurations,
      f0: allF0,
      voiced,
      cepA: allCepA,
      cepR: allCepR,
      emotionInfo: lastEmotionInfo,
      emotionTimeline,
      ms: { phonemes: msPhonemes, network: msNetwork, synth: msSynth, total: t1 - t0 },
    };
  }

  async _speakChunk(text, { speed = 1, pitch = 1, melody = "mean", temperature = 1, seed = 0, breath = 0, emotion = "auto", intensity = 1, emotionText = text } = {}) {
    const t0 = performance.now();
    const phonemes = modelPhonemes(text);
    const { symbols, stresses, longs, n } = this.encode(phonemes);
    const C = this.info.width;
    const tensor = (type, data, dims) => new ort.Tensor(type, data, dims);
    const symT = tensor("int64", symbols, [1, n]);
    const strT = tensor("int64", stresses, [1, n]);
    const lngT = tensor("int64", longs, [1, n]);

    let h, logD, pause;
    let emoTensor = null, zeroEmoTensor = null, useCfg = false, emotionInfo = null;

    if (this.hasFilmEmotions) {
      const E = this.info.emotion;
      const zeroArr = new Float32Array(E);
      zeroEmoTensor = tensor("float32", zeroArr, [1, E]);
      let read0 = null, readC = null;
      let eArr, wordProbs = null;

      if (emotion === "auto" && this.textEmotion && E === 4) {
        // the emotion read from the WORDS of this sentence (see emotion.js): [joy, anger, sadness, fear]
        wordProbs = this.textEmotion.probs(emotionText);
        eArr = Float32Array.from(["joy", "anger", "sadness", "fear"].map((c) => wordProbs[c]));
      } else if (emotion === "auto") {
        read0 = await this.s.text.run({ symbols: symT, stresses: strT, long_flags: lngT, emotion: zeroEmoTensor });
        const probs = read0.emotion_probs.data;
        eArr = new Float32Array(E);
        for (let i = 0; i < E; i++) eArr[i] = probs[i + 1];
      } else if (Array.isArray(emotion)) {
        eArr = Float32Array.from(emotion);
      } else {
        eArr = Float32Array.from(EMOTION_VECTORS[emotion] || zeroArr);
      }

      if (intensity === 0) eArr.fill(0);
      const isActive = eArr.some((v) => Math.abs(v) > 1e-4);
      useCfg = isActive && intensity !== 1 && intensity !== 0;
      emoTensor = isActive ? tensor("float32", eArr, [1, E]) : zeroEmoTensor;

      if (!isActive) {
        read0 = read0 || await this.s.text.run({ symbols: symT, stresses: strT, long_flags: lngT, emotion: zeroEmoTensor });
        readC = read0;
      } else if (useCfg) {
        read0 = read0 || await this.s.text.run({ symbols: symT, stresses: strT, long_flags: lngT, emotion: zeroEmoTensor });
        readC = await this.s.text.run({ symbols: symT, stresses: strT, long_flags: lngT, emotion: emoTensor });
      } else {
        readC = await this.s.text.run({ symbols: symT, stresses: strT, long_flags: lngT, emotion: emoTensor });
      }

      h = readC.h.data;
      logD = useCfg ? cfgBlend(read0.log_durations.data, readC.log_durations.data, intensity) : readC.log_durations.data;
      pause = useCfg ? cfgBlend(read0.pause_logit.data, readC.pause_logit.data, intensity) : readC.pause_logit.data;

      let probs = wordProbs;
      if (!probs) {
        const classes = this.info.emotion_classes || ["neutral", "joy", "anger", "sadness", "fear"];
        const rawProbs = (readC.emotion_probs || read0.emotion_probs).data;
        probs = {};
        classes.forEach((cls, i) => { probs[cls] = rawProbs[i]; });
      }
      emotionInfo = { mode: emotion, reader: wordProbs ? "words" : "network", vector: Array.from(eArr), probs, intensity, active: isActive };
    } else {
      const read = await this.s.text.run({ symbols: symT, stresses: strT, long_flags: lngT });
      h = read.h.data;
      logD = read.log_durations.data;
      pause = read.pause_logit.data;
    }

    // how many 10 ms frames each symbol lasts (Voice.predicted_durations)
    const durations = new Array(n);
    for (let i = 0; i < n; i++) {
      let d = Math.max(0, Math.round(Math.expm1(logD[i]) / speed));
      const isPause = this.pauses.has(Number(symbols[i]));
      if (!isPause) d = Math.max(d, 1);
      else d = pause[i] > 0 ? Math.max(d, 1) : 0;
      durations[i] = d;
    }
    const T = durations.reduce((a, b) => a + b, 0);
    if (T < 2) throw new Error("nessun suono da pronunciare");

    // Length regulator: expand phonemes to 10 ms frames
    const hFrame = new Float32Array(T * C);
    let t = 0;
    for (let i = 0; i < n; i++) {
      for (let k = 0; k < durations[i]; k++, t++) hFrame.set(h.subarray(i * C, (i + 1) * C), t * C);
    }
    const hFrameT = tensor("float32", hFrame, [1, T, C]);
    const tModel = performance.now();

    let aFrame0 = null, aFrameC, p;
    if (this.hasFilmEmotions) {
      if (useCfg) {
        const [pros0, prosC] = await Promise.all([
          this.s.prosody.run({ h_frame: hFrameT, emotion: zeroEmoTensor }),
          this.s.prosody.run({ h_frame: hFrameT, emotion: emoTensor }),
        ]);
        aFrame0 = pros0.a_frame;
        aFrameC = prosC.a_frame;
        p = cfgBlend(pros0.prosody.data, prosC.prosody.data, intensity);
      } else {
        const pros = await this.s.prosody.run({ h_frame: hFrameT, emotion: emoTensor });
        aFrameC = pros.a_frame;
        p = pros.prosody.data;
      }
    } else {
      const pros = await this.s.prosody.run({ h_frame: hFrameT });
      aFrameC = pros.a_frame;
      p = pros.prosody.data;
    }

    let logF0 = new Float32Array(T);
    for (let k = 0; k < T; k++) logF0[k] = p[k * 3];
    if (melody === "painter") {
      logF0 = await this.paint(aFrameC, T, temperature, seed, 16, { aFrame0, emoTensor, zeroEmoTensor, intensity: useCfg ? intensity : 1 });
    }

    const prosody = new Float32Array(T * 3);
    const voiced = new Float32Array(T);
    for (let k = 0; k < T; k++) {
      voiced[k] = p[k * 3 + 1] > 0 ? 1 : 0;
      prosody[k * 3] = logF0[k];
      prosody[k * 3 + 1] = voiced[k];
      prosody[k * 3 + 2] = p[k * 3 + 2];
    }
    const prosT = tensor("float32", prosody, [1, T, 3]);

    let cepAData, cepRData, clickData;
    if (this.hasFilmEmotions) {
      if (useCfg) {
        const [env0, envC] = await Promise.all([
          this.s.envelopes.run({ a_frame: aFrame0, prosody: prosT, emotion: zeroEmoTensor }),
          this.s.envelopes.run({ a_frame: aFrameC, prosody: prosT, emotion: emoTensor }),
        ]);
        cepAData = cfgBlend(env0.cep_a.data, envC.cep_a.data, intensity);
        cepRData = cfgBlend(env0.cep_r.data, envC.cep_r.data, intensity);
        clickData = this.info.n_click ? cfgBlend(env0.click.data, envC.click.data, intensity) : null;
      } else {
        const env = await this.s.envelopes.run({ a_frame: aFrameC, prosody: prosT, emotion: emoTensor });
        cepAData = env.cep_a.data;
        cepRData = env.cep_r.data;
        clickData = this.info.n_click ? env.click.data : null;
      }
    } else {
      const env = await this.s.envelopes.run({ a_frame: aFrameC, prosody: prosT });
      cepAData = env.cep_a.data;
      cepRData = env.cep_r.data;
      clickData = this.info.n_click ? env.click.data : null;
    }

    const nCep = this.info.n_cep, nClick = this.info.n_click;
    const rows = (data, width) => Array.from({ length: T }, (_, k) => data.subarray(k * width, (k + 1) * width));
    const cepA = rows(cepAData, nCep);
    const cepR = rows(cepRData, nCep);
    const click = clickData ? rows(clickData, nClick) : null;
    const f0 = Array.from(logF0, (x) => Math.exp(x * this.info.log_f0_std + this.info.log_f0_mean) * pitch);
    const tSynth = performance.now();
    const { wave, comb, noise } = synthesize({
      f0, voiced, cepA, cepR, click, sr: this.info.sr, seed, freeNoise: this.info.free_noise, breath,
    });
    const t1 = performance.now();
    return {
      wave,
      comb,
      noise,
      phonemes,
      durations,
      f0,
      voiced,
      cepA,
      cepR,
      emotionInfo,
      ms: { phonemes: tModel - t0, network: tSynth - tModel, synth: t1 - tSynth, total: t1 - t0 },
    };
  }

  async paint(aFrame, T, temperature, seed, steps = 16, { aFrame0 = null, emoTensor = null, zeroEmoTensor = null, intensity = 1 } = {}) {
    const random = rng(seed + 12345);
    const x = new Float32Array(T);
    for (let k = 0; k < T; k++) x[k] = random() * temperature;
    const guided = this.hasFilmEmotions && aFrame0 && intensity !== 1;
    for (let s = 0; s < steps; s++) {
      const xT = new ort.Tensor("float32", x, [1, T]);
      const tT = new ort.Tensor("float32", new Float32Array([s / steps]), [1]);
      let arrows;
      if (guided) {
        const [o0, oC] = await Promise.all([
          this.s.painter.run({ x: xT, t: tT, a_frame: aFrame0, emotion: zeroEmoTensor }),
          this.s.painter.run({ x: xT, t: tT, a_frame: aFrame, emotion: emoTensor }),
        ]);
        arrows = cfgBlend(o0.arrows.data, oC.arrows.data, intensity);
      } else if (this.hasFilmEmotions) {
        const out = await this.s.painter.run({ x: xT, t: tT, a_frame: aFrame, emotion: emoTensor });
        arrows = out.arrows.data;
      } else {
        const out = await this.s.painter.run({ x: xT, t: tT, a_frame: aFrame });
        arrows = out.arrows.data;
      }
      for (let k = 0; k < T; k++) x[k] += arrows[k] / steps;
    }
    return x;
  }
}

export function wavBlob(wave, sr) {
  const buffer = new ArrayBuffer(44 + wave.length * 2);
  const v = new DataView(buffer);
  const str = (o, s) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  str(0, "RIFF"); v.setUint32(4, 36 + wave.length * 2, true); str(8, "WAVE"); str(12, "fmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, sr, true);
  v.setUint32(28, sr * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true); str(36, "data");
  v.setUint32(40, wave.length * 2, true);
  for (let i = 0; i < wave.length; i++) {
    v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, wave[i])) * 32767, true);
  }
  return new Blob([buffer], { type: "audio/wav" });
}
