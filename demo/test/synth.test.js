// Compares the JavaScript synthesizer with the Python one on a real sentence of Aria.
import { readFileSync } from "node:fs";
import { synthesize } from "../js/synth.js";

const c = JSON.parse(readFileSync(process.argv[2], "utf8"));
const t0 = performance.now();
const { comb, noise } = synthesize({ f0: c.f0, voiced: c.voiced, cepA: c.cepA, cepR: c.cepR, click: c.click, sr: c.sr, seed: 1 });
const ms = performance.now() - t0;
let worst = 0, peak = 0;
for (let i = 0; i < comb.length; i++) {
  worst = Math.max(worst, Math.abs(comb[i] - c.comb[i]));
  peak = Math.max(peak, Math.abs(c.comb[i]));
}
const rms = [];
for (let t = 0; t < c.noise_rms.length; t++) {
  let s = 0;
  for (let i = t * 240; i < (t + 1) * 240; i++) s += noise[i] * noise[i];
  rms.push(Math.sqrt(s / 240));
}
const log = (x) => x.map((v) => Math.log(v + 1e-9));
const [a, b] = [log(rms), log(c.noise_rms)];
const mean = (x) => x.reduce((p, q) => p + q, 0) / x.length;
const [ma, mb] = [mean(a), mean(b)];
let num = 0, da = 0, db = 0;
for (let i = 0; i < a.length; i++) { num += (a[i] - ma) * (b[i] - mb); da += (a[i] - ma) ** 2; db += (b[i] - mb) ** 2; }
console.log(`comb: largest difference ${(worst / peak).toExponential(2)} of the peak`);
console.log(`noise: frame loudness correlation ${(num / Math.sqrt(da * db)).toFixed(3)}, mean level ${(ma - mb).toFixed(3)} (log units, 0 = same)`);
console.log(`${(comb.length / c.sr).toFixed(2)} s of audio synthesized in ${ms.toFixed(0)} ms`);
