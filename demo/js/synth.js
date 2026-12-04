// The source-filter synthesizer in JavaScript: the same formulas as src/aria/synth.py.
//
// For each 10 ms frame it gets the pitch (f0), whether the frame is voiced, the comb's and the
// noise's spectral envelopes (cepstral coefficients) and the shape of the vocal-fold click, and
// it returns the samples of the wave: a comb of harmonics plus filtered noise.

// --- envelopes: from cepstral numbers to heights and phases ---------------------------------

// log H(f) = c0 + 2 Σ_q c_q cos(2π f q / sr)
function curve(cep, f, sr) {
  let y = cep[0];
  const w = (2 * Math.PI * f) / sr;
  for (let q = 1; q < cep.length; q++) y += 2 * cep[q] * Math.cos(w * q);
  return y;
}

// minimum phase: φ(f) = −2 Σ_q c_q sin(2π f q / sr), plus the click shape 2 Σ_q b_q sin(2π f q / sr)
function phaseOffset(cep, click, f, sr) {
  let y = 0;
  const w = (2 * Math.PI * f) / sr;
  for (let q = 1; q < cep.length; q++) y -= 2 * cep[q] * Math.sin(w * q);
  if (click) for (let q = 1; q <= click.length; q++) y += 2 * click[q - 1] * Math.sin(w * q);
  return y;
}

// --- the comb of harmonics ------------------------------------------------------------------

function harmonics(f0, cepA, click, n, sr) {
  const step = sr / 100;
  const T = f0.length;
  const K = Math.floor(sr / 2 / Math.max(Math.min(...f0), 50));
  // per frame and per harmonic: height and phase offset
  const amp = new Float64Array(T * K);
  const off = new Float64Array(T * K);
  for (let t = 0; t < T; t++) {
    for (let k = 1; k <= K; k++) {
      const f = f0[t] * k;
      const i = t * K + k - 1;
      amp[i] = f < sr / 2 ? Math.exp(curve(cepA[t], f, sr)) : 0;
      off[i] = phaseOffset(cepA[t], click ? click[t] : null, f, sr);
    }
  }
  const out = new Float32Array(n);
  let phase = 0;
  for (let s = 0; s < n; s++) {
    const p = s / step;
    const t0 = Math.min(Math.floor(p), T - 1);
    const t1 = Math.min(t0 + 1, T - 1);
    const w = p - Math.floor(p);
    phase += (f0[t0] * (1 - w) + f0[t1] * w) / sr; // in turns: the vibration's progress
    phase -= Math.floor(phase);
    const angle = 2 * Math.PI * phase;
    let y = 0;
    const a0 = t0 * K;
    const a1 = t1 * K;
    for (let k = 0; k < K; k++) {
      const a = amp[a0 + k] * (1 - w) + amp[a1 + k] * w;
      if (a === 0) continue;
      y += a * Math.cos((k + 1) * angle + off[a0 + k] * (1 - w) + off[a1 + k] * w);
    }
    out[s] = y;
  }
  return out;
}

// --- a small FFT (sizes made of 2, 3 and 5, like 768 = 3 · 256) -----------------------------

function fft(re, im, inverse = false) {
  const n = re.length;
  if (n === 1) return;
  const radix = n % 2 === 0 ? 2 : n % 3 === 0 ? 3 : n % 5 === 0 ? 5 : 0;
  if (!radix) throw new Error(`FFT size ${n} must be made of 2, 3 and 5`);
  const m = n / radix;
  const parts = [];
  for (let r = 0; r < radix; r++) {
    const pr = new Float64Array(m);
    const pi = new Float64Array(m);
    for (let j = 0; j < m; j++) {
      pr[j] = re[j * radix + r];
      pi[j] = im[j * radix + r];
    }
    fft(pr, pi, inverse);
    parts.push([pr, pi]);
  }
  const sign = inverse ? 1 : -1;
  for (let k = 0; k < n; k++) {
    let sr = 0;
    let si = 0;
    for (let r = 0; r < radix; r++) {
      const [pr, pi] = parts[r];
      const angle = (sign * 2 * Math.PI * r * k) / n;
      const c = Math.cos(angle);
      const s = Math.sin(angle);
      const j = k % m;
      sr += pr[j] * c - pi[j] * s;
      si += pr[j] * s + pi[j] * c;
    }
    re[k] = sr;
    im[k] = si;
  }
}

// --- the filtered noise ---------------------------------------------------------------------

// Gaussian random numbers from a seeded generator (mulberry32 + Box-Muller)
export function rng(seed) {
  let a = seed >>> 0;
  const uniform = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return () => Math.sqrt(-2 * Math.log(1 - uniform())) * Math.cos(2 * Math.PI * uniform());
}

// White noise shaped frame by frame by the noise envelope: STFT, multiply, inverse STFT
// (Hann window of 32 ms, one frame every 10 ms, centered frames as torch.stft(center=True)).
function noise(cepR, n, sr, random) {
  const win = Math.round((512 * sr) / 16000);
  const hop = sr / 100;
  const half = win / 2;
  const hann = new Float64Array(win);
  for (let i = 0; i < win; i++) hann[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / win); // periodic, as torch
  const white = new Float64Array(n);
  for (let i = 0; i < n; i++) white[i] = random();
  const padded = new Float64Array(n + win); // reflect padding by half a window on each side
  for (let i = 0; i < n + win; i++) {
    let j = i - half;
    if (j < 0) j = -j;
    if (j >= n) j = 2 * (n - 1) - j;
    padded[i] = white[j];
  }
  const frames = 1 + Math.floor(n / hop);
  const T = Math.min(frames, cepR.length);
  const out = new Float64Array(n + win);
  const norm = new Float64Array(n + win);
  const re = new Float64Array(win);
  const im = new Float64Array(win);
  for (let t = 0; t < frames; t++) {
    const start = t * hop;
    for (let i = 0; i < win; i++) {
      re[i] = padded[start + i] * hann[i];
      im[i] = 0;
    }
    fft(re, im);
    for (let k = 0; k <= half; k++) {
      const g = t < T ? Math.exp(curve(cepR[t], (k * sr) / win, sr)) : 0;
      re[k] *= g;
      im[k] *= g;
      if (k > 0 && k < half) {
        re[win - k] = re[k]; // keep the spectrum symmetric: the result stays real
        im[win - k] = -im[k];
      }
    }
    fft(re, im, true);
    for (let i = 0; i < win; i++) {
      out[start + i] += (re[i] / win) * hann[i];
      norm[start + i] += hann[i] * hann[i];
    }
  }
  const y = new Float32Array(n);
  for (let i = 0; i < n; i++) y[i] = norm[i + half] > 1e-11 ? out[i + half] / norm[i + half] : 0;
  return y;
}

// --- the whole synthesizer ------------------------------------------------------------------

// f0, voiced: arrays of T numbers · cepA, cepR: T arrays of n_cep numbers · click: T arrays or null
// breath (0..1): physical DDSP whisper control — attenuates vocal-fold harmonics and excites
// the mouth's exact formant envelope (cepA) with filtered breath noise.
export function synthesize({ f0, voiced, cepA, cepR, click = null, sr = 24000, seed = 0, freeNoise = true, breath = 0 }) {
  const step = sr / 100;
  const T = f0.length;
  const n = (T - 1) * step;
  const comb = harmonics(f0, cepA, click, n, sr);
  const hiss = noise(cepR, n, sr, rng(seed));
  const b = Math.max(0, Math.min(1, breath || 0));
  let whisper = null;
  if (b > 0) {
    // Shape breath noise with the harmonic vocal-tract formants (cepA), matched in RMS to comb
    const cepW = cepA.map((row, t) => {
      const wRow = new Float32Array(row.length);
      wRow[0] = row[0] + 1.45 + (voiced[t] > 0.5 ? 0 : -12);
      for (let q = 1; q < row.length; q++) wRow[q] = row[q];
      return wRow;
    });
    whisper = noise(cepW, n, sr, rng(seed + 4242));
  }
  const out = new Float32Array(n);
  const combOut = new Float32Array(n);
  const noiseOut = new Float32Array(n);
  for (let s = 0; s < n; s++) {
    const p = s / step;
    const t0 = Math.min(Math.floor(p), T - 1);
    const t1 = Math.min(t0 + 1, T - 1);
    const w = p - Math.floor(p);
    const v = voiced[t0] * (1 - w) + voiced[t1] * w; // the switch on the comb
    const c = comb[s] * v * (1 - b);
    const h = (freeNoise ? hiss[s] : (1 - v * 0.95) * hiss[s]) + (whisper ? whisper[s] * b : 0);
    combOut[s] = c;
    noiseOut[s] = h;
    out[s] = c + h;
  }
  return { wave: out, comb: combOut, noise: noiseOut };
}
