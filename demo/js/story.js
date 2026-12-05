// "Il viaggio di una frase": the explainer as a scroll story. A sticky stage shows the visitor's
// own sentence going through Aria, one chapter at a time; each scene advances with the scroll
// (progress 0 → 1 inside its chapter) and, while the audio plays, follows the playhead.
//
//   read     text → normalized text → phonemes (DOM)
//   time     each sound becomes a bar as long as it lasts
//   melody   the pitch curve, drawn like a filament of wind
//   mouth    the filter of the mouth at each instant, and the fingerprint of each vowel
//   source   three oscilloscopes (comb + breath = voice) and the two layers merging
//   emotions the same sentence with five emotions: five melodies, five lengths

import { lang, t as L } from "./i18n.js?v=1";

const PAUSES = new Set(["|", ",", ";", ":", ".", "!", "?", "…"]);
export const EMOTION_COLORS = { // [light, dark] as "r, g, b"; checked for colour-blind readers in this order:
  neutral: ["86, 98, 115", "160, 171, 186"], //   joy, sadness, anger, fear (neutral is a grey reference)
  joy: ["244, 114, 48", "231, 102, 36"],
  sadness: ["37, 125, 224", "51, 140, 237"],
  anger: ["236, 70, 71", "235, 98, 99"],
  fear: ["106, 76, 226", "152, 135, 239"],
};
const ease = (x) => 1 - Math.pow(1 - Math.min(1, Math.max(0, x)), 3);
const clamp01 = (x) => Math.min(1, Math.max(0, x));

function css(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

export class Story {
  constructor(root, { onListen, onNeedEmotions, reducedMotion = false } = {}) {
    this.root = root;
    this.stage = root.querySelector(".stage");
    this.canvas = root.querySelector("#stage-canvas");
    this.ctx = this.canvas.getContext("2d");
    this.dom = root.querySelector("#stage-dom");
    this.label = root.querySelector("#stage-step");
    this.chapters = [...root.querySelectorAll(".chapter")];
    this.onListen = onListen;
    this.onNeedEmotions = onNeedEmotions;
    this.reduced = reducedMotion;
    this.scene = this.chapters[0]?.dataset.scene || "read";
    this.progress = 0;     // the scroll progress inside the active chapter
    this.shown = 0;        // the progress being displayed (eased towards `progress`)
    this.sceneStart = performance.now();
    this.time = { cur: 0, dur: 0, playing: false };
    this.data = null;
    this.emotions = null;  // { text, versions: [{ key, label, f0, voiced, seconds }] } or "loading"
    this.visible = false;
    this.running = false;
    this.theme();

    root.querySelector("#stage-play")?.addEventListener("click", () => this.onListen?.());
    window.addEventListener("resize", () => { this.resize(); this.kick(); });
    window.addEventListener("scroll", () => this.onScroll(), { passive: true });
    new IntersectionObserver(([e]) => { this.visible = e.isIntersecting; if (this.visible) this.kick(); })
      .observe(this.stage);
    this.resize();
    this.onScroll();
    this.relabel();
  }

  theme() {
    this.dark = document.documentElement.dataset.theme === "dark";
    this.ink = css("--ink") || "#0f1c2e";
    this.ink3 = css("--ink-3") || "#8a9ab0";
    this.line = css("--line") || "rgba(125,174,218,.28)";
    this.kick();
  }

  mood() {
    return css("--mood") || "2, 132, 199";
  }

  resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const r = this.canvas.getBoundingClientRect();
    this.phone = window.innerWidth <= 700; // phones: the scenes are laid out for a short stage, ▶ sits under them
    this.w = Math.max(200, r.width);
    this.h = Math.max(160, r.height);
    this.canvas.width = Math.round(this.w * dpr);
    this.canvas.height = Math.round(this.h * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  // which chapter is in front, and how far through it we are
  onScroll() {
    // phones (≤ 700 px): the stage sits on top and the text is read just under it, so a chapter
    // starts when its title reaches the stage; before the first one, the stage already shows the
    // first scene instead of an empty box
    const phone = window.innerWidth <= 700;
    const vh = window.innerHeight;
    const line = phone ? this.stage.getBoundingClientRect().bottom + vh * 0.06 : vh * (window.innerWidth <= 900 ? 0.8 : 0.55);
    let active = null, p = 0;
    for (const ch of this.chapters) {
      const r = ch.getBoundingClientRect();
      if (r.top <= line && r.bottom > line) {
        active = ch;
        p = clamp01((line - r.top) / Math.max(1, r.height * (phone ? 0.5 : 0.75)));
      }
      ch.classList.toggle("active", ch === active);
    }
    if (!active && phone) { // between two chapters: the one just read, complete (or the first, before them all)
      const read = this.chapters.filter((ch) => ch.getBoundingClientRect().top <= line).pop();
      if (read) { active = read; p = 1; } else active = this.chapters[0];
    }
    if (!active) return;
    if (phone && active === this.chapters[0]) p = Math.max(p, 0.05); // the written sentence is there from the start
    if (phone) this.stage.style.setProperty("--story-p", ((this.chapters.indexOf(active) + p) / this.chapters.length).toFixed(3));
    const scene = active.dataset.scene;
    if (scene !== this.scene) {
      this.scene = scene;
      this.sceneStart = performance.now();
      this.shown = 0;
      this.active = active;
      this.relabel();
      this.stage.dataset.scene = scene;
      this.renderDom();
      if (scene === "emotions" && this.data && !this.emotions) this.onNeedEmotions?.();
      // on phones the five readings are prepared one chapter early, so they are ready on arrival
      if (phone && scene === "source" && this.data && !this.emotions) this.onNeedEmotions?.();
    }
    this.progress = p;
    this.kick();
  }

  // the stage's caption: the chapter's number and title, in the page's language
  relabel() {
    const ch = this.active || this.chapters[0];
    if (!ch) return;
    const h3 = ch.querySelector("h3"), title = h3.querySelector(`[data-l="${lang}"]`) || h3;
    this.label.textContent = `${ch.querySelector(".ch-num").textContent} · ${title.textContent}`;
    this.renderDom();
    this.kick();
  }

  setResult(r) {
    this.data = prepare(r);
    this.emotions = null;
    this.renderDom();
    if (this.scene === "emotions") this.onNeedEmotions?.();
    this.kick();
  }

  setEmotions(e) {
    this.emotions = e;
    this.renderDom();
    this.kick();
  }

  setTime(cur, dur, playing) {
    if (playing && !this.time.playing) this.playStart = performance.now(); // for the merge animation
    this.time = { cur, dur, playing };
    this.kick();
  }

  kick() {
    if (this.running || !this.visible) return;
    this.running = true;
    const loop = () => {
      const target = this.reduced ? 1 : Math.max(this.progress, 0.0);
      const settle = this.reduced ? 1 : 0.12;
      this.shown += (target - this.shown) * settle;
      const age = (performance.now() - this.sceneStart) / 1000;
      this.draw(age);
      const moving = Math.abs(target - this.shown) > 0.002 || age < 1.6 || this.time.playing;
      if (this.visible && moving) requestAnimationFrame(loop);
      else this.running = false;
    };
    requestAnimationFrame(loop);
  }

  // --- the DOM scene (reading) and the overlays --------------------------------------------------

  renderDom() {
    const d = this.data;
    this.dom.innerHTML = "";
    if (this.scene === "read" && d) {
      const original = el("p", "read-l1", d.text);
      const normal = el("p", "read-l2");
      d.normalizedWords.forEach((w) => {
        const s = el("span", w.changed ? "chg" : "", w.text);
        normal.append(s, " ");
      });
      const ipa = el("div", "read-l3");
      d.phonemes.slice(0, 110).forEach((ph, i) => {
        const pause = PAUSES.has(ph);
        const c = el("span", "chip" + (ph.startsWith("ˈ") ? " stressed" : "") + (ph.endsWith("ː") ? " long" : "") + (pause ? " pause" : ""),
          ph === "|" ? "·" : ph);
        c.style.setProperty("--i", String(i));
        ipa.append(c);
      });
      if (d.phonemes.length > 110) ipa.append(el("span", "chip pause", "…"));
      this.dom.append(el("span", "read-tag", L("Scritto", "Written")), original, el("span", "read-tag", L("Detto a parole", "Said in words")), normal,
        el("span", "read-tag", L("Suoni (IPA)", "Sounds (IPA)")), ipa);
    } else if (this.scene === "emotions" && (!this.emotions || this.emotions === "loading")) {
      this.dom.append(el("p", "stage-wait", d ? L("Aria sta dicendo la tua frase in cinque modi…", "Aria is saying your sentence in five ways…")
        : L("Fai parlare Aria in alto.", "Make Aria speak at the top.")));
    } else if (!d) {
      this.dom.append(el("p", "stage-wait", L("Un attimo: Aria sta leggendo la frase…", "One moment: Aria is reading the sentence…")));
    }
  }

  // --- drawing -------------------------------------------------------------------------------------

  draw(age) {
    const ctx = this.ctx;
    ctx.clearRect(0, 0, this.w, this.h);
    const d = this.data;
    const p = ease(this.shown);
    if (this.scene === "read") return this.drawRead(p);
    if (!d) return;
    if (this.scene === "time") this.drawTime(d, p, age);
    else if (this.scene === "melody") this.drawMelody(d, p);
    else if (this.scene === "mouth") this.drawMouth(d, p);
    else if (this.scene === "source") this.drawSource(d, p);
    else if (this.scene === "emotions") this.drawEmotions(p);
  }

  drawRead(p) {
    // three layers appear one after the other as the chapter scrolls
    const dom = this.dom;
    const show = (sel, on) => dom.querySelectorAll(sel).forEach((n) => n.classList.toggle("on", on));
    show(".read-l1, .read-tag:nth-of-type(1)", p > 0.02);
    show(".read-l2", p > 0.3);
    dom.querySelectorAll(".read-tag")[1]?.classList.toggle("on", p > 0.3);
    show(".read-l3", p > 0.55);
    dom.querySelectorAll(".read-tag")[2]?.classList.toggle("on", p > 0.55);
    // the sound being said lights up
    if (this.data && this.time.playing) {
      const f = this.time.cur * 100;
      dom.querySelectorAll(".read-l3 .chip").forEach((c, i) => {
        const s = this.data.starts[i], e = s + (this.data.durations[i] || 0);
        c.classList.toggle("now", f >= s && f < e);
      });
    }
  }

  // a small note on the drawing: a tick pointing at x, and a short text (kept inside the stage)
  note(x, y, text, alpha, { up = true, x0 = 20, x1 = this.w - 20 } = {}) {
    if (alpha <= 0) return;
    const ctx = this.ctx, mood = this.mood();
    ctx.globalAlpha = alpha;
    ctx.font = "600 12px 'Plus Jakarta Sans', sans-serif";
    const w = ctx.measureText(text).width;
    const tx = Math.min(x1 - w / 2, Math.max(x0 + w / 2, x));
    ctx.strokeStyle = `rgba(${mood}, 0.8)`;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(x, up ? y - 16 : y + 16);
    ctx.lineTo(x, up ? y - 6 : y + 6);
    ctx.stroke();
    ctx.fillStyle = this.ink;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(text, tx, y + (up ? 4 : -4));
    ctx.globalAlpha = 1;
  }

  // phones: the notes become numbered dots on the drawing, explained by a legend under it (on a
  // short stage two notes side by side would overlap)
  marker(x, y, n, alpha) {
    if (alpha <= 0) return;
    const ctx = this.ctx;
    ctx.globalAlpha = alpha;
    ctx.fillStyle = `rgb(${this.mood()})`;
    ctx.beginPath(); ctx.arc(x, y, 7.5, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = "#fff";
    ctx.font = "700 10px 'Plus Jakarta Sans', sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(String(n), x, y + 0.5);
    ctx.globalAlpha = 1;
  }

  // notes: [[x, y, text], …] → dots numbered from the left, and the legend's lines from y down
  legend(notes, x0, y, alpha) {
    if (alpha <= 0) return;
    const ctx = this.ctx;
    notes.sort((u, v) => u[0] - v[0]).forEach(([x, yy, text], k) => {
      this.marker(x, yy, k + 1, alpha);
      this.marker(x0 + 7.5, y + k * 18, k + 1, alpha);
      ctx.globalAlpha = alpha;
      ctx.fillStyle = this.ink;
      ctx.font = "600 12px 'Plus Jakarta Sans', sans-serif";
      ctx.textAlign = "left";
      ctx.fillText(text, x0 + 21, y + k * 18 + 0.5);
      ctx.globalAlpha = 1;
    });
  }

  playheadX(x0, x1, viewT = null) {
    const { cur, dur, playing } = this.time;
    if (!dur || (!playing && cur <= 0)) return null;
    if (viewT === null) return x0 + (x1 - x0) * clamp01(cur / dur);
    const f = cur * 100;
    return f > viewT ? null : x0 + ((x1 - x0) * f) / viewT;
  }

  // long texts: the time scenes show the first sentence only, so that words and sounds stay readable
  windowCaption(d, x0, y) {
    if (!d.windowed) return;
    const ctx = this.ctx;
    ctx.fillStyle = this.ink3;
    ctx.font = "12px 'Plus Jakarta Sans', sans-serif";
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";
    ctx.fillText(L("la prima frase", "the first sentence"), x0, y);
  }

  axisTime(d, x0, x1, y) {
    const ctx = this.ctx;
    ctx.fillStyle = this.ink3;
    ctx.font = "11px 'JetBrains Mono', ui-monospace, monospace";
    ctx.textAlign = "center";
    const secs = d.viewT / 100;
    const step = secs > 8 ? 2 : secs > 4 ? 1 : 0.5;
    for (let s = 0; s <= secs + 1e-6; s += step) ctx.fillText(`${s.toFixed(step < 1 ? 1 : 0)} s`, x0 + ((x1 - x0) * s) / secs, y);
  }

  drawTime(d, p, age) {
    const ctx = this.ctx, mood = this.mood();
    const x0 = 24, x1 = this.w - 24;
    const sweep = p * 1.15;
    // the words go over the sounds they are made of, each in the lowest free row (three rows; two on phones)
    ctx.font = "italic 17px 'Instrument Serif', Georgia, serif";
    const rowsRight = new Array(this.phone ? 2 : 3).fill(-Infinity), placed = [];
    for (const w of d.words) {
      if (w.start >= d.viewT) break;
      const cx = x0 + ((x1 - x0) * (w.start + Math.min(w.end, d.viewT))) / 2 / d.viewT;
      const half = ctx.measureText(w.text).width / 2;
      const row = rowsRight.findIndex((right) => cx - half > right + 8); // the lowest free row, or none
      if (row < 0) continue;
      rowsRight[row] = cx + half;
      placed.push({ w, cx, row });
    }
    const nNotes = (d.stressIdx >= 0 ? 1 : 0) + (d.pauseIdx >= 0 ? 1 : 0);
    let mid, H, wordsY, rowGap, capY, axisY, dotsY, legendY;
    if (!this.phone) {
      mid = this.h * 0.5; H = Math.min(120, this.h * 0.32);
      wordsY = mid - H / 2 - 20; rowGap = 21; capY = mid - H / 2 - 92; axisY = mid + H / 2 + 34;
    } else { // phones: a stack from the top, sized to the stage, the bars taking what is left
      const rows = placed.reduce((m, q) => Math.max(m, q.row + 1), 1);
      const cap = d.windowed ? 18 : 0, words = rows * 20, dots = nNotes ? 22 : 8, legend = nNotes ? 6 + nNotes * 18 : 0;
      const fixed = 10 + cap + words + 8 + dots + 16 + legend + 8;
      H = Math.max(36, Math.min(120, this.h - fixed));
      let y = 10 + Math.max(0, (this.h - fixed - H) / 2);
      capY = y + 11; y += cap;
      rowGap = 20; wordsY = y + words - 5; y += words + 8;
      mid = y + H / 2; y += H;
      dotsY = y + 12; y += dots;
      axisY = y + 8; y += 16;
      legendY = y + 6 + 9;
    }
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    for (let i = 0; i < d.phonemes.length; i++) {
      const dur = Math.min(d.durations[i], d.viewT - d.starts[i]);
      if (dur <= 0) continue;
      const a = d.starts[i] / d.viewT, b = (d.starts[i] + dur) / d.viewT;
      const grow = ease((sweep - a) * 6 - 0.2 + Math.min(0.2, age * 0.4));
      if (grow <= 0) continue;
      const ph = d.phonemes[i], pause = PAUSES.has(ph), stressed = ph.startsWith("ˈ");
      const xa = x0 + (x1 - x0) * a, xb = x0 + (x1 - x0) * b;
      const width = Math.max(1, (xb - xa - 2) * grow);
      const height = (pause ? 6 : stressed ? H : H * 0.66) * grow;
      const y = pause ? mid - 3 : mid - height / 2;
      ctx.fillStyle = pause ? this.line : `rgba(${mood}, ${stressed ? 0.9 : 0.38})`;
      roundRect(ctx, xa + 1, y, width, height, Math.min(8, width / 2));
      ctx.fill();
      if (!pause && xb - xa > 18 && grow > 0.8) {
        ctx.fillStyle = stressed ? "#fff" : this.ink;
        ctx.font = `${stressed ? 600 : 500} 13px 'Plus Jakarta Sans', sans-serif`;
        ctx.fillText(ph.replace("ˈ", ""), (xa + xb) / 2, mid);
      }
    }
    ctx.font = "italic 17px 'Instrument Serif', Georgia, serif";
    ctx.textBaseline = "alphabetic";
    for (const { w, cx, row } of placed) {
      const alpha = ease((sweep - w.start / d.viewT) * 5);
      if (alpha <= 0) continue;
      ctx.fillStyle = this.ink;
      ctx.globalAlpha = alpha;
      ctx.fillText(w.text, cx, wordsY - row * rowGap);
      ctx.globalAlpha = 1;
    }
    this.windowCaption(d, x0, capY);
    ctx.textBaseline = "middle";
    this.axisTime(d, x0, x1, axisY);
    // notes: why some bars are long, and where she breathes
    const fade = this.reduced ? 1 : ease((p - 0.8) / 0.2);
    const at = (i) => x0 + ((x1 - x0) * (d.starts[i] + d.durations[i] / 2)) / d.viewT;
    const notes = [];
    if (d.stressIdx >= 0) notes.push([at(d.stressIdx), L("vocale accentata: dura di più", "stressed vowel: it lasts longer")]);
    if (d.pauseIdx >= 0) notes.push([at(d.pauseIdx), L("pausa: qui prende fiato", "pause: a breath here")]);
    if (this.phone) this.legend(notes.map(([x, text]) => [x, dotsY, text]), x0, legendY, fade);
    else notes.sort((u, v) => u[0] - v[0]).forEach(([x, text], k) => {
      const crowded = k > 0 && Math.abs(x - notes[k - 1][0]) < 220;
      this.note(x, mid + H / 2 + 70 + (crowded ? 24 : 0), text, fade, { x0, x1 });
    });
    const x = this.playheadX(x0, x1, d.viewT), reach = this.phone ? 6 : 16;
    if (x !== null) playhead(ctx, x, mid - H / 2 - reach, mid + H / 2 + reach, mood);
  }

  drawMelody(d, p) {
    const ctx = this.ctx, mood = this.mood();
    const lo = d.f0Lo, hi = d.f0Hi, V = d.viewT;
    const runs = d.voicedRuns.filter((r) => r[0] < V);
    const last = runs[runs.length - 1];
    const question = d.question && last && !d.windowed;
    // phones: the curve takes the height left by the caption, the seconds and the legend
    const nNotes = (d.gap ? 1 : 0) + (question || d.accentFrame >= 0 ? 1 : 0);
    const x0 = 54, x1 = this.w - (this.phone ? 18 : 24);
    const y0 = this.phone ? 10 + (d.windowed ? 18 : 0) + 26 : this.h * 0.14;
    const y1 = this.phone ? this.h - 8 - (nNotes ? 6 + nNotes * 18 : 0) - 28 : this.h * 0.8;
    const yOf = (hz) => y1 - ((Math.log(hz) - Math.log(lo)) / (Math.log(hi) - Math.log(lo))) * (y1 - y0);
    this.windowCaption(d, x0, this.phone ? 21 : y0 - 18);
    // Hz grid
    ctx.font = "11px 'JetBrains Mono', ui-monospace, monospace";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    let lastLabel = Infinity;
    for (const hz of d.f0Ticks) {
      const y = yOf(hz);
      ctx.strokeStyle = this.line;
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(x0, y); ctx.lineTo(x1, y); ctx.stroke();
      if (this.phone && Math.abs(lastLabel - y) < 14) continue; // a short stage: labels that would touch are skipped
      lastLabel = y;
      ctx.fillStyle = this.ink3;
      ctx.fillText(`${hz} Hz`, x0 - 8, y);
    }
    // the melody, drawn up to the scroll progress; it breaks where the vocal folds stop
    const upto = Math.floor(V * p);
    ctx.strokeStyle = `rgb(${mood})`;
    ctx.lineWidth = 2.5;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.beginPath();
    let pen = false;
    for (let f = 0; f < upto; f++) {
      if (d.voiced[f] < 0.5) { pen = false; continue; }
      const x = x0 + ((x1 - x0) * f) / V, y = yOf(d.f0[f]);
      if (!pen) { ctx.moveTo(x, y); pen = true; } else ctx.lineTo(x, y);
    }
    ctx.stroke();
    // notes: where the vocal folds stop, and the shape of the ending
    const fade = this.reduced ? 1 : ease((p - 0.75) / 0.25);
    const xt = (f) => x0 + ((x1 - x0) * f) / V;
    if (this.phone) { // numbered dots: in the gap, and just over the point where the voice rises
      const notes = [];
      if (d.gap) notes.push([xt((d.gap[0] + d.gap[1]) / 2), y1 - 9, L("corde ferme: consonante o pausa", "folds at rest: a consonant or a pause")]);
      const f = question ? Math.min(V, last[1]) - 3 : d.accentFrame;
      if (question || d.accentFrame >= 0) notes.push([xt(f), Math.max(y0 - 16, yOf(d.f0[f]) - 15),
        question ? L("una domanda: la voce sale alla fine", "a question: the voice rises at the end") : L("un accento: la voce sale", "a stress: the voice goes up")]);
      ctx.textBaseline = "middle";
      this.axisTime(d, x0, x1, y1 + 16);
      this.legend(notes, x0 - 40, y1 + 28 + 6 + 9 - 3, fade);
    } else {
      if (d.gap) this.note(xt((d.gap[0] + d.gap[1]) / 2), y1 - 14, L("corde ferme: consonante o pausa", "folds at rest: a consonant or a pause"), fade, { up: false, x0, x1 });
      if (question) {
        this.note(xt(Math.min(V, last[1]) - 3), y0 + 4, L("una domanda: la voce sale alla fine", "a question: the voice rises at the end"), fade, { up: false, x0, x1 });
      } else if (d.accentFrame >= 0) {
        this.note(xt(d.accentFrame), yOf(d.f0[d.accentFrame]) - 22, L("un accento: la voce sale", "a stress: the voice goes up"), fade, { up: false, x0, x1 });
      }
      this.axisTime(d, x0, x1, y1 + 26);
    }
    const x = this.playheadX(x0, x1, V);
    if (x !== null) {
      playhead(ctx, x, y0, y1, mood);
      const t = Math.min(d.T - 1, Math.floor(this.time.cur * 100));
      if (d.voiced[t] > 0.5) {
        ctx.fillStyle = `rgb(${mood})`;
        ctx.beginPath(); ctx.arc(x, yOf(d.f0[t]), 6, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = this.ink;
        ctx.textAlign = "left";
        ctx.fillText(`${Math.round(d.f0[t])} Hz`, x + 10, yOf(d.f0[t]) - 12);
      }
    }
  }

  drawMouth(d, p) {
    // one instant of the vocal-tract filter, big, changing as you scroll through the sentence (or
    // as Aria speaks); below, the "fingerprint" of each vowel of the sentence
    const ctx = this.ctx, mood = this.mood();
    const grey = this.dark ? "190, 200, 215" : "110, 122, 140";
    const small = this.h < 520;
    const x0 = small ? 22 : 40, x1 = this.w - (small ? 22 : 34);
    // phones: the title on top, the fingerprints at the bottom, the curve in between
    const prints0 = this.phone ? this.h - 8 - Math.min(110, Math.max(64, this.h * 0.32)) : 0;
    const y0 = this.phone ? 46 : this.h * (small ? 0.2 : 0.2), y1 = this.phone ? prints0 - 28 : this.h * (small ? 0.5 : 0.54);
    const live = this.time.playing; // paused or stopped: the scroll decides (a paused pause would show nothing)
    let t = Math.min(d.T - 1, Math.max(0, Math.floor(live ? this.time.cur * 100 : p * (d.T - 1))));
    if (!live) t = d.nearestSound(t); // scrolling onto a pause: show the nearest sound instead
    const voiced = d.voiced[t] > 0.5;
    const silent = PAUSES.has(d.phonemes[d.phonemeAtFrame[t]] || "|");
    const curve = silent ? null : d.envAt(t);
    const color = voiced ? mood : grey;
    ctx.font = "11px 'JetBrains Mono', ui-monospace, monospace";
    ctx.fillStyle = this.ink3;
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (let k = 0; k <= 5; k++) ctx.fillText(k ? `${k} kHz` : "0 Hz", x0 + ((x1 - x0) * k) / 5, y1 + 8);
    ctx.strokeStyle = this.line;
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(x0, y1); ctx.lineTo(x1, y1); ctx.stroke();
    if (curve) {
      const X = (i) => x0 + ((x1 - x0) * i) / (curve.length - 1), Y = (v) => y1 - v * (y1 - y0);
      ctx.beginPath();
      ctx.moveTo(x0, y1);
      curve.forEach((v, i) => ctx.lineTo(X(i), Y(v)));
      ctx.lineTo(x1, y1);
      ctx.closePath();
      ctx.fillStyle = `rgba(${color}, 0.12)`;
      ctx.fill();
      ctx.beginPath();
      curve.forEach((v, i) => (i ? ctx.lineTo(X(i), Y(v)) : ctx.moveTo(X(i), Y(v))));
      ctx.strokeStyle = `rgb(${color})`;
      ctx.lineWidth = 2.5;
      ctx.lineJoin = "round";
      ctx.stroke();
    }
    // which sound, in which word
    const k = d.phonemeAtFrame[t], ph = d.phonemes[k] || "|";
    const shown = PAUSES.has(ph) ? L("pausa", "pause") : `/${ph.replace("ˈ", "").replace("ː", "")}/`;
    const word = d.wordAtFrame(t);
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";
    ctx.font = `italic ${small ? 26 : 34}px 'Instrument Serif', Georgia, serif`;
    ctx.fillStyle = this.ink;
    const headY = this.phone ? 32 : y0 - 22;
    ctx.fillText(shown, x0, headY);
    const wShown = ctx.measureText(shown).width;
    ctx.font = `${small ? 12 : 13}px 'Plus Jakarta Sans', sans-serif`;
    ctx.fillStyle = this.ink3;
    const note = silent ? L("silenzio: niente da filtrare", "silence: nothing to filter")
      : small ? (voiced ? L("corde accese", "folds vibrating") : L("solo soffio", "breath only"))
      : voiced ? L("corde accese: la bocca fa risuonare il ronzio", "folds vibrating: the mouth shapes the buzz")
      : L("corde ferme: solo soffio", "folds at rest: breath only");
    ctx.fillText(word ? `«${word}» · ${note}` : note, x0 + wShown + 12, headY - 4);
    // the vowels' fingerprints: same sentence, average filter of each vowel
    const prints = d.vowelPrints, n = prints.length;
    if (!n) return;
    const gy0 = this.phone ? prints0 : y1 + (small ? 34 : 48), gy1 = this.h - (this.phone ? 8 : small ? 58 : 66);
    const gap = small ? 6 : 10, cw = (x1 - x0 - gap * (n - 1)) / n;
    const now = voiced ? d.vowelAtFrame[t] : null;
    prints.forEach((pr, j) => {
      const appear = this.reduced ? 1 : ease((p - 0.05 - j * 0.06) / 0.25);
      if (appear <= 0) return;
      const cx0 = x0 + j * (cw + gap), on = now === pr.v;
      ctx.globalAlpha = appear;
      ctx.fillStyle = on ? `rgba(${mood}, 0.14)` : `rgba(${mood}, 0.05)`;
      roundRect(ctx, cx0, gy0, cw, gy1 - gy0, 14);
      ctx.fill();
      if (on) { ctx.strokeStyle = `rgba(${mood}, 0.8)`; ctx.lineWidth = 1.5; ctx.stroke(); }
      ctx.fillStyle = this.ink;
      ctx.font = `italic ${small ? 24 : 30}px 'Instrument Serif', Georgia, serif`;
      ctx.fillText(pr.v, cx0 + 10, gy0 + (small ? 26 : 34));
      if (!small) {
        ctx.font = "11.5px 'Plus Jakarta Sans', sans-serif";
        ctx.fillStyle = this.ink3;
        ctx.fillText(L(pr.hint[0], pr.hint[1]), cx0 + 10, gy0 + 52);
      }
      const my0 = gy0 + (small ? 34 : 62), my1 = gy1 - 10, mx0 = cx0 + 8, mx1 = cx0 + cw - 8;
      ctx.beginPath();
      pr.curve.forEach((v, i) => {
        const x = mx0 + ((mx1 - mx0) * i) / (pr.curve.length - 1), y = my1 - v * (my1 - my0);
        i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
      });
      ctx.strokeStyle = `rgba(${mood}, ${on ? 1 : 0.7})`;
      ctx.lineWidth = on ? 2.2 : 1.6;
      ctx.stroke();
      ctx.globalAlpha = 1;
    });
  }

  drawSource(d, p) {
    const ctx = this.ctx, mood = this.mood();
    const grey = this.dark ? "190, 200, 215" : "110, 122, 140";
    const small = this.h < 520;
    const x0 = small ? 16 : 26, x1 = this.w - (small ? 16 : 26);
    const live = this.time.playing; // paused or stopped: the scroll decides (a paused pause would show nothing)
    // 1. three oscilloscopes: 30 ms of the comb, the breath and the voice, at the playhead (or at
    //    the scroll position). Same scale for all three: in a vowel the breath is small, in an «s» big.
    const sec = live ? this.time.cur : d.showFrame / 100;
    const c = Math.floor(sec * d.sr), half = Math.floor(0.015 * d.sr);
    const sign = small ? 18 : 30, pw = (x1 - x0 - 2 * sign) / 3;
    const py0 = this.phone ? 12 : this.h * 0.1, py1 = this.h * (small ? 0.43 : 0.47), pmid = (py0 + py1) / 2 + 8, pamp = ((py1 - py0) / 2) * 0.72;
    let zooms = 1;
    const panels = [[d.comb, mood, L("corde vocali", "vocal folds"), L("un ronzio regolare", "a regular buzz")],
      [d.noise, grey, L("respiro", "breath"), L("un soffio caotico", "a chaotic hiss")],
      [d.wave, mood, L("la voce", "the voice"), L("la somma dei due", "the sum of the two")]];
    panels.forEach(([sig, color, title, sub], k) => {
      const px0 = x0 + k * (pw + sign);
      ctx.fillStyle = `rgba(${color}, 0.06)`;
      roundRect(ctx, px0, py0, pw, py1 - py0, 14);
      ctx.fill();
      ctx.save();
      ctx.beginPath();
      ctx.rect(px0, py0, pw, py1 - py0);
      ctx.clip();
      ctx.beginPath();
      const N = 2 * half, step = Math.max(1, Math.floor(N / (pw * 1.5)));
      // the breath is often tiny next to the voice: zoomed in (and said so), like a real oscilloscope
      let zoom = 1;
      if (k === 1) {
        let local = 1e-9;
        for (let i = 0; i < N; i++) local = Math.max(local, Math.abs(sig[c - half + i] || 0));
        while (zoom < 32 && (local * zoom * 2) / d.peak < 0.6) zoom *= 2;
        if (zoom > 1) zooms = zoom;
      }
      for (let i = 0; i < N; i += step) {
        const s = sig[c - half + i] || 0, x = px0 + (i / N) * pw, y = pmid - ((s * zoom) / d.peak) * pamp;
        i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
      }
      ctx.strokeStyle = `rgb(${color})`;
      ctx.lineWidth = k === 2 ? 2 : 1.4;
      ctx.stroke();
      ctx.restore();
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillStyle = this.ink;
      ctx.font = `600 ${small ? 11 : 12.5}px 'Plus Jakarta Sans', sans-serif`;
      ctx.fillText(title, px0 + 10, py0 + 20);
      if (!small) {
        ctx.fillStyle = this.ink3;
        ctx.font = "11.5px 'Plus Jakarta Sans', sans-serif";
        ctx.fillText(sub, px0 + 10, py0 + 36);
      }
      if (k === 1 && zooms > 1) {
        ctx.fillStyle = this.ink3;
        ctx.font = "11px 'JetBrains Mono', ui-monospace, monospace";
        ctx.fillText(L(`ingrandito ×${zooms}`, `zoomed ×${zooms}`), px0 + 10, py1 - 12);
      }
      if (k < 2) {
        ctx.textAlign = "center";
        ctx.fillStyle = this.ink3;
        ctx.font = `300 ${small ? 18 : 26}px 'Plus Jakarta Sans', sans-serif`;
        ctx.fillText(k === 0 ? "+" : "=", px0 + pw + sign / 2, pmid + 8);
      }
    });
    ctx.textAlign = "left";
    ctx.fillStyle = this.ink3;
    ctx.font = "11px 'JetBrains Mono', ui-monospace, monospace";
    ctx.fillText(L(`30 ms a ${sec.toFixed(2).replace(".", ",")} s`, `30 ms at ${sec.toFixed(2)} s`), x0, py1 + 18);
    // 2. the whole sentence: the comb and the breath slide into the voice, with the scroll or,
    //    when ▶ is pressed, by themselves
    const playMerge = this.time.playing && this.playStart ? ease((performance.now() - this.playStart) / 1500) : 0;
    const merge = Math.max(this.reduced ? 1 : ease((p - 0.55) / 0.35), playMerge);
    const oy0 = py1 + (small ? 34 : 46), oy1 = this.h - (this.phone ? 10 : small ? 54 : 62), laneH = (oy1 - oy0) / 3;
    const yComb = oy0 + laneH * 0.5, yNoise = oy0 + laneH * 1.5, yVoice = oy0 + laneH * 2.5;
    const amp = laneH * 0.36, lx = x0 + (small ? 0 : 92);
    const lane = (env, y, color, alpha, label) => {
      const n = env.length;
      ctx.fillStyle = `rgba(${color}, ${alpha})`;
      ctx.beginPath();
      for (let i = 0; i < n; i++) ctx.lineTo(lx + ((x1 - lx) * i) / (n - 1), y - env[i] * amp);
      for (let i = n - 1; i >= 0; i--) ctx.lineTo(lx + ((x1 - lx) * i) / (n - 1), y + env[i] * amp);
      ctx.closePath();
      ctx.fill();
      if (!small && alpha > 0.05) {
        ctx.fillStyle = this.ink3;
        ctx.globalAlpha = Math.min(1, alpha * 2);
        ctx.font = "600 11.5px 'Plus Jakarta Sans', sans-serif";
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(label, x0, y);
        ctx.globalAlpha = 1;
      }
    };
    lane(d.combEnv, yComb + (yVoice - yComb) * merge, mood, 0.6 * (1 - merge), L("corde vocali", "vocal folds"));
    lane(d.noiseEnv, yNoise + (yVoice - yNoise) * merge, grey, 0.55 * (1 - merge), L("respiro", "breath"));
    if (merge > 0) lane(d.waveEnv, yVoice, mood, 0.85 * merge, L("la voce", "the voice"));
    const x = this.playheadX(lx, x1);
    if (x !== null) playhead(ctx, x, oy0 - 6, oy1 + 6, mood);
  }

  drawEmotions(p) {
    // five rows, one per emotion: its melody in colour over the neutral one in grey, the same time
    // and pitch scales for all; the row ends where that reading ends (sadness is longer)
    const e = this.emotions;
    if (!e || e === "loading") return;
    const ctx = this.ctx, small = this.h < 520;
    const lx = small ? 12 : 24, x0 = small ? 92 : 128, x1 = this.w - (small ? 12 : 24);
    const y0 = this.phone ? 10 : this.h * 0.08, y1 = this.h - (this.phone ? 26 : small ? 70 : 84), rowH = (y1 - y0) / e.versions.length;
    const maxSec = Math.max(...e.versions.map((v) => v.seconds));
    const all = e.versions.flatMap((v) => v.f0.filter((f, k) => v.voiced[k] > 0.5));
    const lo = Math.max(60, Math.min(...all) * 0.95), hi = Math.max(...all) * 1.03;
    const neutral = e.versions.find((v) => v.key === "neutral");
    const path = (v, top, bottom, upto) => {
      const yOf = (hz) => bottom - ((Math.log(hz) - Math.log(lo)) / (Math.log(hi) - Math.log(lo))) * (bottom - top);
      ctx.beginPath();
      let pen = false;
      for (let k = 0; k < upto; k++) {
        if (v.voiced[k] < 0.5) { pen = false; continue; }
        const x = x0 + ((x1 - x0) * (k / 100)) / maxSec, y = yOf(v.f0[k]);
        if (!pen) { ctx.moveTo(x, y); pen = true; } else ctx.lineTo(x, y);
      }
    };
    e.versions.forEach((v, k) => {
      const color = EMOTION_COLORS[v.key][this.dark ? 1 : 0];
      const local = this.reduced ? 1 : ease((p - k * 0.08) / 0.45);
      if (local <= 0) return;
      const top = y0 + k * rowH + 6, bottom = y0 + (k + 1) * rowH - 6;
      const active = e.playing === v.key, dim = e.playing && !active;
      ctx.globalAlpha = local * (dim ? 0.35 : 1);
      ctx.strokeStyle = this.line;
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(x0, bottom + 6); ctx.lineTo(x1, bottom + 6); ctx.stroke();
      if (neutral && v !== neutral) {  // the reference: the neutral reading, in grey
        path(neutral, top, bottom, neutral.f0.length);
        ctx.strokeStyle = `rgba(${EMOTION_COLORS.neutral[this.dark ? 1 : 0]}, 0.35)`;
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }
      path(v, top, bottom, Math.floor(v.f0.length * local));
      ctx.strokeStyle = `rgb(${color})`;
      ctx.lineWidth = active ? 3 : 2.2;
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.stroke();
      // the name and the length, at the left; a tick where this reading ends
      ctx.fillStyle = this.ink;
      ctx.font = `600 ${small ? 11.5 : 13}px 'Plus Jakarta Sans', sans-serif`;
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillText(v.label, lx, (top + bottom) / 2);
      ctx.fillStyle = this.ink3;
      ctx.font = `${small ? 10.5 : 11.5}px 'JetBrains Mono', ui-monospace, monospace`;
      ctx.fillText(`${v.seconds.toFixed(1).replace(".", L(",", "."))} s`, lx, (top + bottom) / 2 + (small ? 14 : 17));
      const xe = x0 + ((x1 - x0) * v.seconds) / maxSec;
      ctx.strokeStyle = `rgb(${color})`;
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(xe, bottom + 1); ctx.lineTo(xe, bottom + 6); ctx.stroke();
      ctx.globalAlpha = 1;
      if (active && this.time.playing) playhead(ctx, x0 + ((x1 - x0) * this.time.cur) / maxSec, top - 4, bottom + 4, color);
    });
    ctx.fillStyle = this.ink3;
    ctx.font = "11px 'JetBrains Mono', ui-monospace, monospace";
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";
    ctx.fillText(this.w < 440 ? L("in grigio: la lettura neutra", "in grey: the neutral reading")  // a phone-width stage
      : L("in grigio: la lettura neutra · stessa scala per tutte", "in grey: the neutral reading · one scale for all"), x0, y1 + (this.phone ? 18 : 22));
  }
}

// --- data preparation ---------------------------------------------------------------------------

function prepare(r) {
  const T = r.f0.length;
  const starts = [];
  let f = 0;
  for (const d of r.durations) { starts.push(f); f += d; }
  // voiced stretches
  const voicedRuns = [];
  let a = -1;
  for (let t = 0; t <= T; t++) {
    const v = t < T && r.voiced[t] > 0.5;
    if (v && a < 0) a = t;
    if (!v && a >= 0) { voicedRuns.push([a, t]); a = -1; }
  }
  // long texts: the time scenes show the first sentence (if it lasts at least 1.5 s), else 6 s
  let viewT = T;
  if (T > 650) {
    let end = -1;
    for (let i = 0; i < r.phonemes.length; i++) if (".!?…".includes(r.phonemes[i])) { end = starts[i] + r.durations[i]; break; }
    viewT = end >= 150 && end < T ? end : 600;
  }
  const vf = r.f0.filter((x, t) => t < viewT && r.voiced[t] > 0.5).sort((x, y) => x - y);
  const q = (k) => vf[Math.floor(k * (vf.length - 1))] || 200;
  const f0Lo = Math.max(60, q(0.02) * 0.88), f0Hi = q(0.98) * 1.08;
  // the words as said (normalized), marking those that changed from the written text
  const writtenWords = new Set((r.text.toLowerCase().match(/[\p{L}\p{N}']+/gu) || []));
  const normalizedWords = r.normalized.split(/\s+/).filter(Boolean)
    .map((w) => ({ text: w, changed: !writtenWords.has(w.toLowerCase().replace(/[^\p{L}\p{N}']/gu, "")) }));
  const nCep = r.cepA[0].length;
  // the words over the time line: runs of sounds between pauses, with the words as said
  const runs = [];
  let run = null;
  r.phonemes.forEach((ph, i) => {
    if (PAUSES.has(ph)) run = null;
    else if (!run) { run = { start: starts[i], end: starts[i] + r.durations[i] }; runs.push(run); }
    else run.end = starts[i] + r.durations[i];
  });
  const said = r.normalized.split(/\s+/).filter(Boolean);
  const words = said.length === runs.length ? runs.map((x, k) => ({ ...x, text: said[k] })) : [];
  // waveform envelopes for the source scene
  const cols = 420;
  const env = (x) => {
    const out = new Float32Array(cols), step = Math.max(1, Math.floor(x.length / cols));
    let peak = 1e-6;
    for (let c = 0; c < cols; c++) {
      let m = 0;
      for (let i = c * step; i < Math.min(x.length, (c + 1) * step); i++) m = Math.max(m, Math.abs(x[i]));
      out[c] = m;
      peak = Math.max(peak, m);
    }
    return out.map((v) => v / peak);
  };
  // the mouth scene: the filter (0–5 kHz) of any frame, which sound and word each frame belongs to,
  // and the average filter of each vowel of the sentence
  const nBins = 110, envTable = new Float32Array(nBins * nCep);
  for (let i = 0; i < nBins; i++) {
    const w = (2 * Math.PI * ((i / (nBins - 1)) * 5000)) / r.sr;
    envTable[i * nCep] = 1;
    for (let k = 1; k < nCep; k++) envTable[i * nCep + k] = 2 * Math.cos(w * k);
  }
  const envDb = (cep) => {
    const out = new Float32Array(nBins);
    for (let i = 0; i < nBins; i++) {
      let y = 0;
      for (let k = 0; k < nCep; k++) y += cep[k] * envTable[i * nCep + k];
      // the voice loses about 9 dB per octave towards the treble: compensated for the drawing
      // (pre-emphasis, as in speech analysis), so that the higher hills show too
      const f = Math.max(100, (i / (nBins - 1)) * 5000);
      out[i] = y * 8.686 + 9 * Math.log2(f / 500);
    }
    return out;
  };
  const scaleEnv = (db) => {  // each curve on its own height, 45 dB tall, lightly smoothed (≈130 Hz):
    let top = -Infinity;      // the fine ripples go, the hills (the formants) stay where they are
    for (const v of db) top = Math.max(top, v);
    let y = Array.from(db, (v) => Math.max(0, Math.min(1, (v - (top - 45)) / 45)));
    for (let pass = 0; pass < 2; pass++) y = y.map((v, i) => (y[Math.max(0, i - 1)] + 2 * v + y[Math.min(y.length - 1, i + 1)]) / 4);
    return y;
  };
  const envAt = (t) => scaleEnv(envDb(r.voiced[t] > 0.5 ? r.cepA[t] : r.cepR[t]));
  const phonemeAtFrame = new Int16Array(T);
  r.durations.forEach((dur, i) => { for (let k = starts[i]; k < Math.min(T, starts[i] + dur); k++) phonemeAtFrame[k] = i; });
  const BASE = { a: "a", e: "e", "ɛ": "e", i: "i", o: "o", "ɔ": "o", u: "u" };
  const HINTS = { a: ["bocca aperta", "mouth open"], e: ["bocca a metà", "mouth half open"], i: ["sorriso, lingua avanti", "a smile, tongue forward"],
    o: ["labbra tonde", "rounded lips"], u: ["labbra a cerchio", "lips in a circle"] };
  const vowelAtFrame = Array.from(phonemeAtFrame, (i) => BASE[(r.phonemes[i] || "").replace("ˈ", "").replace("ː", "")] || null);
  const sums = {};
  r.phonemes.forEach((ph, i) => {
    const v = BASE[ph.replace("ˈ", "").replace("ː", "")];
    const dur = r.durations[i] || 0;
    if (!v || dur < 3) return;
    for (let k = starts[i] + Math.floor(dur / 4); k < starts[i] + dur - Math.floor(dur / 4); k++) {
      if (r.voiced[k] < 0.5) continue;
      sums[v] = sums[v] || { cep: new Float64Array(nCep), n: 0 };
      for (let q = 0; q < nCep; q++) sums[v].cep[q] += r.cepA[k][q];
      sums[v].n++;
    }
  });
  const vowelPrints = ["a", "e", "i", "o", "u"].filter((v) => sums[v])
    .map((v) => ({ v, hint: HINTS[v], curve: scaleEnv(envDb(Array.from(sums[v].cep, (x) => x / sums[v].n))) }));
  const wordAtFrame = (t) => (words.find((w) => t >= w.start && t < w.end) || {}).text || "";
  const nearestSound = (t) => {  // the nearest voiced sound (a vowel, an m…), else any sound
    for (const voicedOnly of [true, false]) {
      for (let k = 0; k < T; k++) {
        for (const u of [t + k, t - k]) {
          if (u < 0 || u >= T || PAUSES.has(r.phonemes[phonemeAtFrame[u]])) continue;
          if (!voicedOnly || r.voiced[u] > 0.5) return u;
        }
      }
    }
    return t;
  };
  // didactic notes: the longest stressed vowel, the longest pause inside the sentence, the biggest
  // silent stretch of the vocal folds, whether it is a question
  let stressIdx = -1, pauseIdx = -1, accentFrame = -1;
  r.phonemes.forEach((ph, i) => {
    if (starts[i] + r.durations[i] > viewT) return;
    if (ph.startsWith("ˈ") && (stressIdx < 0 || r.durations[i] > r.durations[stressIdx])) stressIdx = i;
    if (PAUSES.has(ph) && i > 0 && i < r.phonemes.length - 1 && r.durations[i] > 0 && (pauseIdx < 0 || r.durations[i] > r.durations[pauseIdx])) pauseIdx = i;
    if (ph.startsWith("ˈ")) {  // the highest point reached on a stressed vowel
      for (let k = starts[i]; k < starts[i] + r.durations[i]; k++) {
        if (r.voiced[k] > 0.5 && (accentFrame < 0 || r.f0[k] > r.f0[accentFrame])) accentFrame = k;
      }
    }
  });
  // what the oscilloscopes show when nothing plays: the middle of the longest stressed vowel
  const showFrame = stressIdx >= 0 ? starts[stressIdx] + Math.floor(r.durations[stressIdx] / 2) : nearestSound(Math.floor(T / 3));
  let gap = null;
  for (let k = 1; k < voicedRuns.length; k++) {
    if (voicedRuns[k][0] >= viewT) break;
    const g = [voicedRuns[k - 1][1], voicedRuns[k][0]];
    if (!gap || g[1] - g[0] > gap[1] - gap[0]) gap = g;
  }
  let peak = 1e-6;
  for (let i = 0; i < r.wave.length; i++) peak = Math.max(peak, Math.abs(r.wave[i]));
  return {
    envAt, phonemeAtFrame, vowelAtFrame, vowelPrints, wordAtFrame, nearestSound, stressIdx, pauseIdx, gap,
    viewT, windowed: viewT < T, accentFrame, showFrame,
    question: /\?\s*$/.test(r.text), comb: r.comb, noise: r.noise, wave: r.wave, sr: r.sr, peak,
    text: r.text, normalizedWords, phonemes: r.phonemes, durations: r.durations, starts, T,
    f0: r.f0, voiced: r.voiced, voicedRuns, f0Lo, f0Hi, f0Ticks: niceTicks(f0Lo, f0Hi),
    words, combEnv: env(r.comb), noiseEnv: env(r.noise), waveEnv: env(r.wave),
  };
}


function niceTicks(lo, hi) {
  const out = [];
  for (const hz of [80, 100, 120, 150, 180, 200, 250, 300, 350, 400, 500]) if (hz > lo * 1.05 && hz < hi * 0.97) out.push(hz);
  return out.length > 4 ? out.filter((_, i) => i % 2 === 0) : out;
}

function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text;
  return n;
}

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

function playhead(ctx, x, y0, y1, color) {
  ctx.strokeStyle = `rgba(${color}, 0.9)`;
  ctx.lineWidth = 1.5;
  ctx.setLineDash([3, 4]);
  ctx.beginPath(); ctx.moveTo(x, y0); ctx.lineTo(x, y1); ctx.stroke();
  ctx.setLineDash([]);
}
