// Interactive high-DPI visualizations for Aria's explainer web app:
//   1. HeroWaveform  — clean airy waveform in the top player with click/drag scrubbing
//   2. PitchCanvas   — Stage 3 (Decoder A): F0 melody curve in Hz + voiced/unvoiced regions
//   3. FormantCanvas — Stage 4 (Decoder B): live 60 fps vocal-tract spectral filter (0–8 kHz)
//                      computed directly from the 60 cepstral coefficients of the current frame!

function isDark() {
  return document.documentElement.dataset.theme === "dark";
}

function setupCanvas(canvas) {
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(260, Math.round(rect.width));
  const h = Math.max(90, Math.round(rect.height));
  if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
    canvas.width = w * dpr;
    canvas.height = h * dpr;
  }
  return { w, h, dpr };
}

function bindScrub(canvas, hasData, onSeek) {
  let dragging = false;
  const fire = (e) => {
    if (!hasData() || !onSeek) return;
    const rect = canvas.getBoundingClientRect();
    onSeek(Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width)));
  };
  canvas.addEventListener("pointerdown", (e) => {
    if (!hasData()) return;
    dragging = true;
    canvas.setPointerCapture(e.pointerId);
    fire(e);
  });
  canvas.addEventListener("pointermove", (e) => { if (dragging) fire(e); });
  const end = () => { dragging = false; };
  canvas.addEventListener("pointerup", end);
  canvas.addEventListener("pointercancel", end);
}

// ---------------------------------------------------------------------------------------
// 1. Hero Waveform (clean, serene top player)
// ---------------------------------------------------------------------------------------

export class HeroWaveform {
  constructor(canvas, { onSeek } = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.bins = null;
    this.progress = 0;
    this.playing = false;
    this.phase = 0;
    bindScrub(canvas, () => Boolean(this.bins), onSeek);
    window.addEventListener("resize", () => this.request());
    this.request();
  }

  setWave(wave) {
    const B = 220;
    const out = new Float32Array(B);
    const n = wave.length;
    let maxV = 1e-4;
    for (let i = 0; i < B; i++) {
      const s0 = Math.floor((i * n) / B);
      const s1 = Math.max(s0 + 1, Math.floor(((i + 1) * n) / B));
      let sum = 0, pk = 0;
      for (let s = s0; s < s1; s++) {
        const v = Math.abs(wave[s]);
        if (v > pk) pk = v;
        sum += v * v;
      }
      out[i] = 0.5 * pk + 0.5 * Math.sqrt(sum / (s1 - s0)) * 2.1;
      if (out[i] > maxV) maxV = out[i];
    }
    for (let i = 0; i < B; i++) out[i] = Math.min(1, out[i] / maxV);
    this.bins = out;
    this.progress = 0;
    this.request();
  }

  setProgress(p, playing = false) {
    this.progress = Math.max(0, Math.min(1, p));
    this.playing = playing;
    this.request();
  }

  // drawn only when something changes (not 60 times a second while idle)
  request() {
    if (this.pending) return;
    this.pending = true;
    requestAnimationFrame(() => { this.pending = false; this._draw(); });
  }

  _draw() {
    const { w, h, dpr } = setupCanvas(this.canvas);
    const ctx = this.ctx;
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    const dark = isDark();
    const midY = h * 0.5;
    ctx.strokeStyle = dark ? "rgba(236,235,230,0.14)" : "rgba(28,27,25,0.12)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, midY);
    ctx.lineTo(w, midY);
    ctx.stroke();

    if (!this.bins) {  // nothing said yet: a quiet baseline
      ctx.restore();
      return;
    }

    const playX = this.progress * w;
    const B = this.bins.length;
    const barW = w / B;
    const pastColor = dark ? "rgba(236, 235, 230, 0.88)" : "rgba(28, 27, 25, 0.82)";
    const futureColor = dark ? "rgba(236, 235, 230, 0.22)" : "rgba(28, 27, 25, 0.18)";

    for (let i = 0; i < B; i++) {
      const x = i * barW;
      const amp = Math.max(1.5, this.bins[i] * h * 0.41);
      ctx.fillStyle = x <= playX ? pastColor : futureColor;
      ctx.beginPath();
      ctx.roundRect(x + 0.6, midY - amp, Math.max(1.6, barW - 1.4), amp * 2, 2);
      ctx.fill();
    }

    if (this.progress > 0 || this.playing) {
      ctx.strokeStyle = dark ? "#9dbbe0" : "#1d3a5f";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(playX, 6);
      ctx.lineTo(playX, h - 6);
      ctx.stroke();
    }
    ctx.restore();
  }
}

// ---------------------------------------------------------------------------------------
// 2. Stage 3: Decoder A — Pitch F0 (Hz) & Voiced / Unvoiced regions
// ---------------------------------------------------------------------------------------

export class PitchCanvas {
  constructor(canvas, { onSeek } = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.data = null;
    this.progress = 0;
    bindScrub(canvas, () => Boolean(this.data), onSeek);
    window.addEventListener("resize", () => this.draw());
  }

  setData(f0, voiced) {
    const vals = [];
    for (let k = 0; k < f0.length; k++) if (voiced[k] > 0.5 && f0[k] > 50) vals.push(f0[k]);
    vals.sort((a, b) => a - b);
    const lo = vals.length ? Math.floor((vals[Math.floor(vals.length * 0.02)] * 0.88) / 10) * 10 : 120;
    const hi = vals.length ? Math.ceil((vals[Math.floor(vals.length * 0.98)] * 1.12) / 10) * 10 : 300;
    this.data = { f0, voiced, lo, hi: Math.max(hi, lo + 60) };
    this.progress = 0;
    this.draw();
  }

  setProgress(p) {
    this.progress = Math.max(0, Math.min(1, p));
    this.draw();
  }

  draw() {
    const { w, h, dpr } = setupCanvas(this.canvas);
    const ctx = this.ctx;
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    const dark = isDark();
    const padL = 44, padR = 10, padT = 14, padB = 20;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    if (!this.data) {
      ctx.fillStyle = dark ? "#6c84a3" : "#6e849e";
      ctx.font = '13px "Plus Jakarta Sans", system-ui, sans-serif';
      ctx.textAlign = "center";
      ctx.fillText("La curva della melodia (F0) apparirà qui", w / 2, h / 2 + 4);
      ctx.restore();
      return;
    }

    const { f0, voiced, lo, hi } = this.data;
    const T = f0.length;
    const toX = (k) => padL + (k / Math.max(1, T - 1)) * plotW;
    const toY = (hz) => padT + (1 - Math.max(0, Math.min(1, (hz - lo) / (hi - lo)))) * plotH;

    // Horizontal Hz guide lines
    ctx.font = '11px "JetBrains Mono", monospace';
    ctx.textAlign = "right";
    for (let i = 0; i <= 2; i++) {
      const hz = Math.round(lo + ((hi - lo) * i) / 2);
      const y = toY(hz);
      ctx.strokeStyle = dark ? "rgba(148,197,255,0.09)" : "rgba(14,116,184,0.09)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(w - padR, y);
      ctx.stroke();
      ctx.fillStyle = dark ? "#7c94b3" : "#6e849e";
      ctx.fillText(`${hz}Hz`, padL - 6, y + 3.5);
    }

    // Voiced vs unvoiced background bands
    const frameW = plotW / Math.max(1, T);
    for (let k = 0; k < T; k++) {
      if (voiced[k] > 0.5) {
        ctx.fillStyle = dark ? "rgba(56,189,248,0.09)" : "rgba(14,165,233,0.09)";
        ctx.fillRect(padL + k * frameW, padT, Math.ceil(frameW + 0.5), plotH);
      }
    }

    // F0 curve (future vs played)
    const playX = padL + this.progress * plotW;
    const strokeCurve = (past, color, lw) => {
      ctx.save();
      ctx.beginPath();
      if (past) ctx.rect(padL, 0, Math.max(0, playX - padL), h);
      else ctx.rect(playX, 0, Math.max(0, w - playX), h);
      ctx.clip();
      ctx.strokeStyle = color;
      ctx.lineWidth = lw;
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      let open = false;
      for (let k = 0; k < T; k++) {
        if (voiced[k] > 0.5) {
          const x = toX(k), y = toY(f0[k]);
          if (!open) { ctx.beginPath(); ctx.moveTo(x, y); open = true; }
          else ctx.lineTo(x, y);
        } else if (open) {
          ctx.stroke();
          open = false;
        }
      }
      if (open) ctx.stroke();
      ctx.restore();
    };
    strokeCurve(false, dark ? "rgba(125,211,252,0.40)" : "rgba(2,132,199,0.34)", 2.2);
    strokeCurve(true, dark ? "#7dd3fc" : "#0284c7", 2.8);

    // Playhead + live F0 dot
    if (this.progress > 0) {
      ctx.strokeStyle = dark ? "rgba(125,211,252,0.7)" : "rgba(2,132,199,0.65)";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(playX, padT);
      ctx.lineTo(playX, h - padB);
      ctx.stroke();

      const k = Math.min(T - 1, Math.round(this.progress * (T - 1)));
      if (voiced[k] > 0.5) {
        ctx.fillStyle = dark ? "#a5b4fc" : "#4f46e5";
        ctx.beginPath();
        ctx.arc(playX, toY(f0[k]), 4.5, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    ctx.restore();
  }
}

// ---------------------------------------------------------------------------------------
// 3. Stage 4: Decoder B — Live Vocal-Tract Formant Filter (0 – 8 kHz from 60 cepstra)
// ---------------------------------------------------------------------------------------

export class FormantCanvas {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.data = null; // { cepA, cepR, voiced, f0, sr }
    this.frame = 0;
    this.cosTable = null;
    this.nFreqs = 128;
    this.maxHz = 8000;
    window.addEventListener("resize", () => this.draw());
  }

  _buildTable(nCep, sr) {
    if (this.cosTable && this.cosTable.nCep === nCep && this.cosTable.sr === sr) return;
    const M = this.nFreqs;
    const tbl = new Float32Array(M * nCep);
    for (let i = 0; i < M; i++) {
      const f = (i / (M - 1)) * this.maxHz;
      const w = (2 * Math.PI * f) / sr;
      tbl[i * nCep] = 1.0;
      for (let q = 1; q < nCep; q++) tbl[i * nCep + q] = 2.0 * Math.cos(w * q);
    }
    this.cosTable = { nCep, sr, tbl };
  }

  _evalDb(cep) {
    const { nCep, tbl } = this.cosTable;
    const M = this.nFreqs;
    const out = new Float32Array(M);
    const scale = 20 / Math.LN10; // natural log -> dB
    for (let i = 0; i < M; i++) {
      let y = 0;
      const off = i * nCep;
      for (let q = 0; q < nCep; q++) y += cep[q] * tbl[off + q];
      out[i] = y * scale;
    }
    return out;
  }

  setData(cepA, cepR, voiced, f0, sr) {
    this._buildTable(cepA[0].length, sr);
    this.data = { cepA, cepR, voiced, f0, sr };
    // Start on the first voiced frame so the user immediately sees a rich vowel formant curve
    let firstVoiced = 0;
    for (let k = 0; k < voiced.length; k++) {
      if (voiced[k] > 0.5) { firstVoiced = k; break; }
    }
    this.frame = firstVoiced;
    this.draw();
  }

  setFrame(frameIdx) {
    if (!this.data) return;
    this.frame = Math.max(0, Math.min(this.data.cepA.length - 1, frameIdx));
    this.draw();
  }

  draw() {
    const { w, h, dpr } = setupCanvas(this.canvas);
    const ctx = this.ctx;
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    const dark = isDark();
    const padL = 14, padR = 14, padT = 14, padB = 22;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    if (!this.data) {
      ctx.fillStyle = dark ? "#6c84a3" : "#6e849e";
      ctx.font = '13px "Plus Jakarta Sans", system-ui, sans-serif';
      ctx.textAlign = "center";
      ctx.fillText("Il profilo del filtro della bocca (formanti) si animerà qui", w / 2, h / 2 + 4);
      ctx.restore();
      return;
    }

    const { cepA, cepR, voiced } = this.data;
    const t = this.frame;
    const isVoiced = voiced[t] > 0.5;
    const harmDb = this._evalDb(cepA[t]);
    const noiseDb = this._evalDb(cepR[t]);

    // Frequency axis labels (0, 2, 4, 6, 8 kHz)
    ctx.font = '10.5px "JetBrains Mono", monospace';
    ctx.textAlign = "center";
    for (const khz of [0, 2, 4, 6, 8]) {
      const x = padL + (khz / 8) * plotW;
      ctx.strokeStyle = dark ? "rgba(148,197,255,0.08)" : "rgba(14,116,184,0.08)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x, padT);
      ctx.lineTo(x, padT + plotH);
      ctx.stroke();
      ctx.fillStyle = dark ? "#7c94b3" : "#6e849e";
      ctx.fillText(`${khz} kHz`, x === padL ? x + 14 : (khz === 8 ? x - 14 : x), h - 6);
    }

    const dbMin = -115, dbMax = -10;
    const toY = (db) => padT + (1 - Math.max(0, Math.min(1, (db - dbMin) / (dbMax - dbMin)))) * plotH;
    const M = this.nFreqs;

    const drawCurve = (arr, stroke, fill, lw) => {
      ctx.beginPath();
      for (let i = 0; i < M; i++) {
        const x = padL + (i / (M - 1)) * plotW;
        const y = toY(arr[i]);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.strokeStyle = stroke;
      ctx.lineWidth = lw;
      ctx.stroke();
      if (fill) {
        ctx.lineTo(padL + plotW, padT + plotH);
        ctx.lineTo(padL, padT + plotH);
        ctx.closePath();
        ctx.fillStyle = fill;
        ctx.fill();
      }
    };

    // Noise filter envelope (always present, prominent during s/f/sc/pauses)
    drawCurve(
      noiseDb,
      dark ? "rgba(103,232,249,0.70)" : "rgba(8,145,178,0.65)",
      dark ? "rgba(103,232,249,0.12)" : "rgba(6,182,212,0.12)",
      isVoiced ? 1.5 : 2.5,
    );

    // Vocal-tract harmonic filter envelope (formants — vivid when voiced!)
    drawCurve(
      harmDb,
      isVoiced ? (dark ? "#7dd3fc" : "#0284c7") : (dark ? "rgba(125,211,252,0.22)" : "rgba(2,132,199,0.22)"),
      isVoiced ? (dark ? "rgba(56,189,248,0.18)" : "rgba(14,165,233,0.16)") : null,
      isVoiced ? 2.6 : 1.3,
    );

    ctx.restore();
  }
}

// ---------------------------------------------------------------------------------------
// 4. Interactive 2D Emotion Mesh (maps unit disc (x, y) <-> 4D FiLM [joy, anger, sadness, fear])
//    Top (+y) = Rabbia · Right (+x) = Gioia · Bottom (-y) = Tristezza · Left (-x) = Paura · Center = Neutro
// ---------------------------------------------------------------------------------------

export class EmotionMesh {
  constructor(canvas, { onChange, onCommit } = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.onChange = onChange;
    this.onCommit = onCommit;
    this.x = 0; // [-1, 1]: -fear .. +joy
    this.y = 0; // [-1, 1]: -sadness .. +anger
    this.dragging = false;

    const updateFromEvent = (e) => {
      const rect = canvas.getBoundingClientRect();
      const pad = 26;
      const cx = rect.width / 2;
      const cy = rect.height / 2;
      const rMax = Math.min(cx, cy) - pad;
      let nx = (e.clientX - rect.left - cx) / rMax;
      let ny = -(e.clientY - rect.top - cy) / rMax; // +y is UP
      const r = Math.hypot(nx, ny);
      if (r > 1) { nx /= r; ny /= r; }
      if (r < 0.08) { nx = 0; ny = 0; } // clean snap to exact Neutro at center
      this.x = nx;
      this.y = ny;
      this.draw();
      this.onChange?.(this.getVector());
    };

    const toNeutral = () => {
      lastReset = performance.now();
      this.setVector([0, 0, 0, 0]);
      this.onChange?.(this.getVector());
      this.onCommit?.(this.getVector());
    };
    // touch screens have no reliable double-click: two quick taps in the same spot reset to neutral
    let lastTap = 0, tapX = 0, tapY = 0, lastReset = 0;
    canvas.addEventListener("pointerdown", (e) => {
      if (e.pointerType === "touch") {
        const now = performance.now();
        if (now - lastTap < 320 && Math.hypot(e.clientX - tapX, e.clientY - tapY) < 32) {
          lastTap = 0;
          toNeutral();
          return;
        }
        lastTap = now; tapX = e.clientX; tapY = e.clientY;
      }
      this.dragging = true;
      canvas.setPointerCapture(e.pointerId);
      updateFromEvent(e);
    });
    canvas.addEventListener("pointermove", (e) => {
      if (this.dragging) updateFromEvent(e);
    });
    const finish = () => {
      if (!this.dragging) return;
      this.dragging = false;
      this.draw();
      this.onCommit?.(this.getVector());
    };
    canvas.addEventListener("pointerup", finish);
    canvas.addEventListener("pointercancel", finish);
    canvas.addEventListener("dblclick", () => {
      if (performance.now() - lastReset < 600) return; // a double tap already did it
      toNeutral();
    });
    window.addEventListener("resize", () => this.draw());
  }

  getVector() {
    // [joy, anger, sadness, fear] in [0, 1]^4
    const clamp = (v) => Math.round(Math.max(0, Math.min(1, v)) * 100) / 100;
    return [
      clamp(this.x),
      clamp(this.y),
      clamp(-this.y),
      clamp(-this.x),
    ];
  }

  setVector([joy = 0, anger = 0, sadness = 0, fear = 0]) {
    let nx = joy - fear;
    let ny = anger - sadness;
    const r = Math.hypot(nx, ny);
    if (r > 1) { nx /= r; ny /= r; }
    this.x = nx;
    this.y = ny;
    this.draw();
  }

  draw() {
    const rect = this.canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const size = Math.max(180, Math.round(Math.min(rect.width || 220, rect.height || 220)));
    if (this.canvas.width !== size * dpr || this.canvas.height !== size * dpr) {
      this.canvas.width = size * dpr;
      this.canvas.height = size * dpr;
    }
    const ctx = this.ctx;
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, size, size);

    const dark = isDark();
    const cx = size / 2, cy = size / 2;
    const R = size / 2 - 26;

    // the disc: rings and axes in hairlines; the four emotions at the four ends (flat, no glow)
    const ink = dark ? "236, 235, 230" : "28, 27, 25";
    const COL = dark
      ? { joy: "231, 102, 36", anger: "235, 98, 99", sadness: "51, 140, 237", fear: "152, 135, 239" }
      : { joy: "244, 114, 48", anger: "236, 70, 71", sadness: "37, 125, 224", fear: "106, 76, 226" };
    ctx.fillStyle = getComputedStyle(document.documentElement).getPropertyValue("--surface").trim() || (dark ? "#1c1c1a" : "#fffdf9");
    ctx.beginPath(); ctx.arc(cx, cy, R, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = `rgba(${ink}, 0.10)`;
    ctx.lineWidth = 1;
    for (const frac of [0.33, 0.66]) { ctx.beginPath(); ctx.arc(cx, cy, R * frac, 0, Math.PI * 2); ctx.stroke(); }
    ctx.beginPath();
    ctx.moveTo(cx - R, cy); ctx.lineTo(cx + R, cy);
    ctx.moveTo(cx, cy - R); ctx.lineTo(cx, cy + R);
    ctx.stroke();
    ctx.strokeStyle = `rgba(${ink}, 0.30)`;
    ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.arc(cx, cy, R, 0, Math.PI * 2); ctx.stroke();
    // the mixtures in the four quadrants
    ctx.font = '500 9.5px "Plus Jakarta Sans", system-ui, sans-serif';
    ctx.fillStyle = `rgba(${ink}, 0.45)`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    const q = R * 0.56;
    const names = this.names || { panic: "panico", fury: "foga", anguish: "angoscia", nostalgia: "nostalgia",
      anger: "rabbia", sadness: "tristezza", fear: "paura", joy: "gioia" };
    ctx.fillText(names.panic, cx - q * 0.78, cy - q * 0.78);
    ctx.fillText(names.fury, cx + q * 0.78, cy - q * 0.78);
    ctx.fillText(names.anguish, cx - q * 0.78, cy + q * 0.78);
    ctx.fillText(names.nostalgia, cx + q * 0.78, cy + q * 0.78);
    // the four ends: a coloured tick on the rim and the name in ink
    const ends = [["anger", cx, cy - R, 0], ["sadness", cx, cy + R, 0], ["fear", cx - R, cy, -Math.PI / 2], ["joy", cx + R, cy, Math.PI / 2]];
    ctx.font = '600 10.5px "Plus Jakarta Sans", system-ui, sans-serif';
    for (const [key, x, y, rot] of ends) {
      ctx.fillStyle = `rgb(${COL[key]})`;
      ctx.beginPath(); ctx.arc(x, y, 4, 0, Math.PI * 2); ctx.fill();
      ctx.save();
      const off = 14, dx = x === cx ? 0 : Math.sign(x - cx) * off, dy = y === cy ? 0 : Math.sign(y - cy) * off;
      ctx.translate(x + dx, y + dy);
      ctx.rotate(rot);
      ctx.fillStyle = `rgb(${ink})`;
      ctx.fillText(names[key].toUpperCase(), 0, 0);
      ctx.restore();
    }
    ctx.fillStyle = `rgba(${ink}, 0.35)`;
    ctx.beginPath(); ctx.arc(cx, cy, 2.5, 0, Math.PI * 2); ctx.fill();
    // the point and its colour: the mixture of the four
    const ox = cx + this.x * R;
    const oy = cy - this.y * R;
    const [j, a, s, f] = this.getVector();
    const sum = j + a + s + f;
    let rgb = dark ? [160, 171, 186] : [86, 98, 115];
    if (sum > 0.01) {
      const parts = [[j, COL.joy], [a, COL.anger], [s, COL.sadness], [f, COL.fear]].map(([w, c]) => [w, c.split(",").map(Number)]);
      rgb = [0, 1, 2].map((ch) => Math.round(parts.reduce((acc, [w, c]) => acc + w * c[ch], 0) / sum));
    }
    if (sum > 0.01) {
      ctx.strokeStyle = `rgba(${rgb.join(",")}, 0.7)`;
      ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(ox, oy); ctx.stroke();
    }
    ctx.fillStyle = `rgb(${rgb.join(",")})`;
    ctx.beginPath(); ctx.arc(ox, oy, this.dragging ? 8.5 : 7, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = dark ? "#151514" : "#ffffff";
    ctx.lineWidth = 2;
    ctx.stroke();

    ctx.restore();
  }
}
