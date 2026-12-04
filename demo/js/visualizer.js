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
    this._loop();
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
  }

  setProgress(p, playing = false) {
    this.progress = Math.max(0, Math.min(1, p));
    this.playing = playing;
  }

  _loop() {
    this.phase += this.playing ? 0.05 : 0.015;
    this._draw();
    requestAnimationFrame(() => this._loop());
  }

  _draw() {
    const { w, h, dpr } = setupCanvas(this.canvas);
    const ctx = this.ctx;
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    const dark = isDark();
    const midY = h * 0.5;
    ctx.strokeStyle = dark ? "rgba(148,197,255,0.08)" : "rgba(14,116,184,0.08)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, midY);
    ctx.lineTo(w, midY);
    ctx.stroke();

    if (!this.bins) {
      const ribbons = [
        { c: dark ? "rgba(56,189,248,0.45)" : "rgba(14,165,233,0.42)", a: 12, f: 2.0, s: 1.0, lw: 2 },
        { c: dark ? "rgba(129,140,248,0.26)" : "rgba(99,102,241,0.24)", a: 9, f: 3.1, s: -0.7, lw: 1.5 },
        { c: dark ? "rgba(103,232,249,0.20)" : "rgba(6,182,212,0.22)", a: 15, f: 1.4, s: 0.55, lw: 1.3 },
      ];
      for (const r of ribbons) {
        ctx.strokeStyle = r.c;
        ctx.lineWidth = r.lw;
        ctx.beginPath();
        for (let x = 0; x <= w; x += 4) {
          const u = x / w;
          const y = midY + Math.sin(u * Math.PI * 2 * r.f + this.phase * r.s) * r.a * Math.sin(u * Math.PI);
          if (x === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }
      ctx.restore();
      return;
    }

    const playX = this.progress * w;
    const B = this.bins.length;
    const barW = w / B;
    const pastColor = dark ? "rgba(56, 189, 248, 0.90)" : "rgba(2, 132, 199, 0.85)";
    const futureColor = dark ? "rgba(125, 211, 252, 0.22)" : "rgba(14, 165, 233, 0.22)";

    for (let i = 0; i < B; i++) {
      const x = i * barW;
      const amp = Math.max(1.5, this.bins[i] * h * 0.41);
      ctx.fillStyle = x <= playX ? pastColor : futureColor;
      ctx.beginPath();
      ctx.roundRect(x + 0.6, midY - amp, Math.max(1.6, barW - 1.4), amp * 2, 2);
      ctx.fill();
    }

    if (this.progress > 0 || this.playing) {
      ctx.strokeStyle = dark ? "#7dd3fc" : "#0284c7";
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

    canvas.addEventListener("pointerdown", (e) => {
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
      this.setVector([0, 0, 0, 0]);
      this.onChange?.(this.getVector());
      this.onCommit?.(this.getVector());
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

    // Soft atmospheric 4-pole color mesh clipped to disc
    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, R, 0, Math.PI * 2);
    ctx.clip();

    ctx.fillStyle = dark ? "rgba(12, 22, 40, 0.9)" : "rgba(246, 250, 255, 0.95)";
    ctx.fillRect(0, 0, size, size);

    const poles = [
      { px: cx, py: cy - R, rgb: "239, 68, 68" },   // Rabbia (top)
      { px: cx + R, py: cy, rgb: "245, 158, 11" },  // Gioia (right)
      { px: cx, py: cy + R, rgb: "59, 130, 246" },  // Tristezza (bottom)
      { px: cx - R, py: cy, rgb: "139, 92, 246" },  // Paura (left)
    ];
    for (const p of poles) {
      const g = ctx.createRadialGradient(p.px, p.py, 2, p.px, p.py, R * 1.15);
      g.addColorStop(0, `rgba(${p.rgb}, ${dark ? 0.34 : 0.25})`);
      g.addColorStop(0.55, `rgba(${p.rgb}, ${dark ? 0.10 : 0.08})`);
      g.addColorStop(1, `rgba(${p.rgb}, 0)`);
      ctx.fillStyle = g;
      ctx.fillRect(0, 0, size, size);
    }

    // Concentric rings
    ctx.strokeStyle = dark ? "rgba(148,197,255,0.14)" : "rgba(15,48,87,0.10)";
    ctx.lineWidth = 1;
    for (const frac of [0.33, 0.66, 1.0]) {
      ctx.beginPath();
      ctx.arc(cx, cy, R * frac, 0, Math.PI * 2);
      ctx.stroke();
    }

    // Cardinal & subtle diagonal mesh lines
    ctx.beginPath();
    ctx.moveTo(cx - R, cy); ctx.lineTo(cx + R, cy);
    ctx.moveTo(cx, cy - R); ctx.lineTo(cx, cy + R);
    ctx.stroke();

    ctx.strokeStyle = dark ? "rgba(148,197,255,0.07)" : "rgba(15,48,87,0.05)";
    const d = R * Math.SQRT1_2;
    ctx.beginPath();
    ctx.moveTo(cx - d, cy - d); ctx.lineTo(cx + d, cy + d);
    ctx.moveTo(cx + d, cy - d); ctx.lineTo(cx - d, cy + d);
    ctx.stroke();

    // Subtle quadrant blend hints inside the disc
    ctx.font = '500 9.5px "Plus Jakarta Sans", system-ui, sans-serif';
    ctx.fillStyle = dark ? "rgba(180,205,235,0.42)" : "rgba(65,85,110,0.46)";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    const q = R * 0.56;
    ctx.fillText("panico", cx - q * 0.78, cy - q * 0.78);
    ctx.fillText("foga", cx + q * 0.78, cy - q * 0.78);
    ctx.fillText("angoscia", cx - q * 0.78, cy + q * 0.78);
    ctx.fillText("nostalgia", cx + q * 0.78, cy + q * 0.78);
    ctx.restore();

    // Outer disc border
    ctx.strokeStyle = dark ? "rgba(125,211,252,0.28)" : "rgba(14,116,184,0.22)";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.arc(cx, cy, R, 0, Math.PI * 2);
    ctx.stroke();

    // Pole labels outside the disc
    ctx.font = '700 10.5px "Plus Jakarta Sans", system-ui, sans-serif';
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillStyle = dark ? "#fca5a5" : "#b91c1c";
    ctx.fillText("RABBIA", cx, cy - R - 13);
    ctx.fillStyle = dark ? "#93c5fd" : "#1d4ed8";
    ctx.fillText("TRISTEZZA", cx, cy + R + 13);
    ctx.save();
    ctx.fillStyle = dark ? "#c4b5fd" : "#6d28d9";
    ctx.translate(cx - R - 13, cy);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText("PAURA", 0, 0);
    ctx.restore();
    ctx.save();
    ctx.fillStyle = dark ? "#fcd34d" : "#b45309";
    ctx.translate(cx + R + 13, cy);
    ctx.rotate(Math.PI / 2);
    ctx.fillText("GIOIA", 0, 0);
    ctx.restore();

    // Center neutral anchor dot
    ctx.fillStyle = dark ? "rgba(148,197,255,0.45)" : "rgba(15,48,87,0.25)";
    ctx.beginPath();
    ctx.arc(cx, cy, 3, 0, Math.PI * 2);
    ctx.fill();

    // Active orb position & blended color
    const ox = cx + this.x * R;
    const oy = cy - this.y * R;
    const [j, a, s, f] = this.getVector();
    const sum = j + a + s + f;
    let cr = 2, cg = 132, cb = 199;
    if (sum > 0.01) {
      cr = Math.round((j * 245 + a * 239 + s * 59 + f * 139) / sum);
      cg = Math.round((j * 158 + a * 68 + s * 130 + f * 92) / sum);
      cb = Math.round((j * 11 + a * 68 + s * 246 + f * 246) / sum);
    }

    // Tether line from center
    if (sum > 0.01) {
      ctx.strokeStyle = `rgba(${cr},${cg},${cb},0.65)`;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(ox, oy);
      ctx.stroke();
    }

    // Soft halo around orb
    const halo = ctx.createRadialGradient(ox, oy, 2, ox, oy, this.dragging ? 24 : 18);
    halo.addColorStop(0, `rgba(${cr},${cg},${cb},0.48)`);
    halo.addColorStop(1, `rgba(${cr},${cg},${cb},0)`);
    ctx.fillStyle = halo;
    ctx.beginPath();
    ctx.arc(ox, oy, this.dragging ? 24 : 18, 0, Math.PI * 2);
    ctx.fill();

    // Crisp luminous puck
    ctx.fillStyle = `rgb(${cr},${cg},${cb})`;
    ctx.beginPath();
    ctx.arc(ox, oy, this.dragging ? 8.5 : 7, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2.2;
    ctx.stroke();

    ctx.restore();
  }
}
