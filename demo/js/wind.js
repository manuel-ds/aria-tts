// The wind behind Aria ("aria" is Italian for air): thin filaments of air that drift along a
// smooth, slowly changing flow field. Their mood follows the emotion (colour, speed, swirl,
// lift, trembling) and, while Aria speaks, her voice: loudness → speed and brightness,
// pitch → lift, breath (unvoiced sounds like s, f) → scattered gusts. The pointer stirs it.

// --- 3D simplex noise (Stefan Gustavson's algorithm, public domain) --------------------------
const GRAD = [[1, 1, 0], [-1, 1, 0], [1, -1, 0], [-1, -1, 0], [1, 0, 1], [-1, 0, 1], [1, 0, -1], [-1, 0, -1],
  [0, 1, 1], [0, -1, 1], [0, 1, -1], [0, -1, -1]];
const PERM = new Uint8Array(512);
{
  const p = Array.from({ length: 256 }, (_, i) => i);
  let s = 1337;
  for (let i = 255; i > 0; i--) {
    s = (s * 16807) % 2147483647;
    const j = s % (i + 1);
    [p[i], p[j]] = [p[j], p[i]];
  }
  for (let i = 0; i < 512; i++) PERM[i] = p[i & 255];
}
function noise3(x, y, z) {
  const F3 = 1 / 3, G3 = 1 / 6;
  const s = (x + y + z) * F3;
  const i = Math.floor(x + s), j = Math.floor(y + s), k = Math.floor(z + s);
  const t = (i + j + k) * G3;
  const x0 = x - i + t, y0 = y - j + t, z0 = z - k + t;
  let i1, j1, k1, i2, j2, k2;
  if (x0 >= y0) {
    if (y0 >= z0) { i1 = 1; j1 = 0; k1 = 0; i2 = 1; j2 = 1; k2 = 0; }
    else if (x0 >= z0) { i1 = 1; j1 = 0; k1 = 0; i2 = 1; j2 = 0; k2 = 1; }
    else { i1 = 0; j1 = 0; k1 = 1; i2 = 1; j2 = 0; k2 = 1; }
  } else if (y0 < z0) { i1 = 0; j1 = 0; k1 = 1; i2 = 0; j2 = 1; k2 = 1; }
  else if (x0 < z0) { i1 = 0; j1 = 1; k1 = 0; i2 = 0; j2 = 1; k2 = 1; }
  else { i1 = 0; j1 = 1; k1 = 0; i2 = 1; j2 = 1; k2 = 0; }
  const corners = [[x0, y0, z0, 0, 0, 0], [x0 - i1 + G3, y0 - j1 + G3, z0 - k1 + G3, i1, j1, k1],
    [x0 - i2 + 2 * G3, y0 - j2 + 2 * G3, z0 - k2 + 2 * G3, i2, j2, k2], [x0 - 1 + 0.5, y0 - 1 + 0.5, z0 - 1 + 0.5, 1, 1, 1]];
  const ii = i & 255, jj = j & 255, kk = k & 255;
  let n = 0;
  for (const [cx, cy, cz, di, dj, dk] of corners) {
    let tt = 0.6 - cx * cx - cy * cy - cz * cz;
    if (tt > 0) {
      const g = GRAD[PERM[ii + di + PERM[jj + dj + PERM[kk + dk]]] % 12];
      tt *= tt;
      n += tt * tt * (g[0] * cx + g[1] * cy + g[2] * cz);
    }
  }
  return 32 * n; // about -1 … 1
}

// --- moods ---------------------------------------------------------------------------------
// colour: [light theme, dark theme] · speed · curl: how much the air swirls · lift: up (-) / down (+)
// · jitter: trembling · fade: shorter (higher) or longer (lower) trails
const MOODS = {
  neutral: { light: [86, 98, 115], dark: [160, 171, 186], speed: 1.0, curl: 0.55, lift: 0.0, jitter: 0.0, fade: 0.05 },
  joy: { light: [244, 114, 48], dark: [231, 102, 36], speed: 1.75, curl: 0.85, lift: -0.5, jitter: 0.04, fade: 0.06 },
  anger: { light: [236, 70, 71], dark: [235, 98, 99], speed: 2.5, curl: 1.45, lift: 0.0, jitter: 0.32, fade: 0.09 },
  sadness: { light: [37, 125, 224], dark: [51, 140, 237], speed: 0.42, curl: 0.28, lift: 0.42, jitter: 0.0, fade: 0.025 },
  fear: { light: [106, 76, 226], dark: [152, 135, 239], speed: 1.3, curl: 0.95, lift: -0.12, jitter: 0.62, fade: 0.07 },
};
const KEYS = ["neutral", "joy", "anger", "sadness", "fear"];
const PARAMS = ["speed", "curl", "lift", "jitter", "fade"];

function blend(vec) {
  // vec = [joy, anger, sadness, fear] in 0…1. The strongest emotion leads (mixing all the colours
  // would give mud): from 60% on it counts as the full emotion (a doubtful reading only tints the
  // wind), the others add a tint.
  const v = (vec || [0, 0, 0, 0]).map((x) => Math.max(0, x));
  const top = Math.max(...v);
  const strength = Math.min(1, top / 0.6);
  const weights = [1 - strength, ...v.map((x) => (top > 0 ? strength * (x / top) ** 2 : 0))];
  const total = weights.reduce((a, b) => a + b, 0) || 1;
  const mood = { light: [0, 0, 0], dark: [0, 0, 0] };
  for (const p of PARAMS) mood[p] = 0;
  KEYS.forEach((k, i) => {
    const w = weights[i] / total;
    for (const p of PARAMS) mood[p] += w * MOODS[k][p];
    for (let c = 0; c < 3; c++) {
      mood.light[c] += w * MOODS[k].light[c];
      mood.dark[c] += w * MOODS[k].dark[c];
    }
  });
  return mood;
}

/** The mood colour of an emotion vector, as "r, g, b" for CSS (rgb(var(--mood))). */
export function moodRGB(vec, dark = false) {
  const c = blend(vec)[dark ? "dark" : "light"];
  return c.map((v) => Math.round(v)).join(", ");
}

export class Wind {
  constructor(canvas, { reducedMotion = false } = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.reduced = reducedMotion;
    this.mood = blend(null);
    this.target = blend(null);
    this.voice = { amp: 0, lift: 0, breath: 0 };
    this.voiceTarget = { amp: 0, lift: 0, breath: 0 };
    this.pointer = { x: -1e4, y: -1e4, active: false };
    this.time = Math.random() * 100;
    this.running = false;
    this.visible = true;
    this.last = 0;
    this.resize();
    window.addEventListener("resize", () => this.resize());
    const host = canvas.parentElement;
    host.addEventListener("pointermove", (e) => {
      const r = canvas.getBoundingClientRect();
      this.pointer = { x: e.clientX - r.left, y: e.clientY - r.top, active: true };
    });
    host.addEventListener("pointerleave", () => { this.pointer.active = false; });
    new IntersectionObserver(([entry]) => {
      this.visible = entry.isIntersecting;
      if (this.visible) this.start();
    }).observe(canvas);
    document.addEventListener("visibilitychange", () => { if (!document.hidden) this.start(); });
  }

  resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    const { width, height } = this.canvas.getBoundingClientRect();
    this.w = Math.max(1, width);
    this.h = Math.max(1, height);
    this.canvas.width = Math.round(this.w * dpr);
    this.canvas.height = Math.round(this.h * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const n = Math.round(Math.min(1500, Math.max(380, (this.w * this.h) / 1000)));
    this.n = n;
    this.x = new Float32Array(n);
    this.y = new Float32Array(n);
    this.life = new Float32Array(n);
    for (let i = 0; i < n; i++) this.spawn(i, true);
    if (this.reduced) this.still();
  }

  spawn(i, anywhere = false) {
    // most new air enters from the left (the wind blows to the right), some appears anywhere
    if (anywhere || Math.random() < 0.55) {
      this.x[i] = Math.random() * this.w;
      this.y[i] = Math.random() * this.h;
    } else {
      this.x[i] = -10 * Math.random();
      this.y[i] = Math.random() * this.h;
    }
    this.life[i] = 80 + Math.random() * 220;
  }

  /** The emotion as [joy, anger, sadness, fear], each 0…1: the wind changes mood smoothly. */
  setEmotion(vec) {
    this.target = blend(vec);
    this.start();
  }

  /** Aria's voice right now: amp 0…1 (loudness), pitch relative to her usual (in octaves), voiced or not. */
  setVoice({ amp = 0, pitch = 0, voiced = true } = {}) {
    this.voiceTarget = { amp, lift: voiced ? -pitch * 1.6 : 0, breath: voiced ? 0 : amp };
  }

  start() {
    if (this.running || this.reduced || !this.visible || document.hidden) return;
    this.running = true;
    this.last = performance.now();
    const loop = (now) => {
      if (!this.visible || document.hidden) { this.running = false; return; }
      const dt = Math.min(3, (now - this.last) / 16.67);
      this.last = now;
      this.step(dt);
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
  }

  step(dt) {
    const m = this.mood, T = this.target;
    const k = 1 - Math.pow(0.965, dt); // smooth mood changes (about a second)
    for (const p of PARAMS) m[p] += (T[p] - m[p]) * k;
    for (let c = 0; c < 3; c++) {
      m.light[c] += (T.light[c] - m.light[c]) * k;
      m.dark[c] += (T.dark[c] - m.dark[c]) * k;
    }
    const kv = 1 - Math.pow(0.7, dt);
    for (const p of ["amp", "lift", "breath"]) this.voice[p] += (this.voiceTarget[p] - this.voice[p]) * kv;

    const ctx = this.ctx;
    const dark = document.documentElement.dataset.theme === "dark";
    // fade the old trails towards transparent: the page background shows through
    ctx.globalCompositeOperation = "destination-out";
    ctx.fillStyle = `rgba(0,0,0,${Math.min(0.2, m.fade * dt * (1 + this.voice.amp))})`;
    ctx.fillRect(0, 0, this.w, this.h);
    ctx.globalCompositeOperation = dark ? "lighter" : "source-over";

    const { amp, lift: voiceLift, breath } = this.voice;
    this.time += 0.0016 * dt * (0.5 + 0.5 * m.speed) * (1 + amp);
    const scale = 0.0021, speed = 1.15 * m.speed * (1 + 2.4 * amp), curl = Math.PI * m.curl * (1 + 0.6 * amp);
    const lift = m.lift + voiceLift, jitter = m.jitter + 1.8 * breath;
    const P = this.pointer, R = 150, R2 = R * R;
    const rgb = dark ? m.dark : m.light;
    const alpha = (dark ? 0.32 : 0.34) + 0.45 * amp;

    ctx.lineWidth = 1 + 0.9 * amp;
    ctx.strokeStyle = `rgba(${rgb[0] | 0},${rgb[1] | 0},${rgb[2] | 0},${alpha})`;
    ctx.beginPath();
    for (let i = 0; i < this.n; i++) {
      const x = this.x[i], y = this.y[i];
      const angle = noise3(x * scale, y * scale, this.time) * curl;
      let vx = Math.cos(angle) * speed;
      let vy = (Math.sin(angle) + lift) * speed * 0.8;
      if (jitter > 0.001) {
        vx += (Math.random() - 0.5) * jitter * 3.2;
        vy += (Math.random() - 0.5) * jitter * 3.2;
      }
      if (P.active) {
        const dx = x - P.x, dy = y - P.y, d2 = dx * dx + dy * dy;
        if (d2 < R2 && d2 > 1) {
          const d = Math.sqrt(d2), f = (1 - d / R) * 3.2;
          vx += (-dy / d + 0.5 * dx / d) * f;
          vy += (dx / d + 0.5 * dy / d) * f;
        }
      }
      const nx = x + vx * dt, ny = y + vy * dt;
      ctx.moveTo(x, y);
      ctx.lineTo(nx, ny);
      this.x[i] = nx;
      this.y[i] = ny;
      this.life[i] -= dt;
      if (this.life[i] < 0 || nx < -20 || nx > this.w + 20 || ny < -20 || ny > this.h + 20) this.spawn(i);
    }
    ctx.stroke();
    ctx.globalCompositeOperation = "source-over";
  }

  // prefers-reduced-motion: a single still image of the filaments, no animation
  still() {
    this.ctx.clearRect(0, 0, this.w, this.h);
    for (let s = 0; s < 90; s++) this.step(1);
  }
}
