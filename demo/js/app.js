// The Aria demo page: the hero (wind, words, emotion chips), the story of a sentence (sticky stage
// + chapters), the lab (examples, knobs, emotion mesh) — all following the same audio playback.

import { wavBlob } from "./aria.js?v=5";
import { AriaClient } from "./aria_client.js?v=1";
import { EmotionMesh, HeroWaveform } from "./visualizer.js?v=4";
import { Wind, moodRGB } from "./wind.js?v=4";
import { EMOTION_COLORS, Story } from "./story.js?v=12";
import { lang, num, onLang, setLang, t } from "./i18n.js?v=1";

const $ = (id) => document.getElementById(id);

// Each example can optionally glide the Emotion Mesh to a fitting point (vec: [joy, anger, sadness, fear])
// or keep the user's current emotion when vec is null (great for comparing the same sentence across the mesh!).
const EXAMPLES = [
  { label: ["Presentazione", "Introduction"], vec: [0, 0, 0, 0], text: "Ciao, piacere di conoscerti! Sono Aria, una voce italiana nata da zero." },
  { label: ["Stessa frase, ogni emozione", "Same sentence, any emotion"], vec: null, text: "Non posso credere che sia successo davvero." },
  { label: ["Numeri e data", "Numbers and a date"], vec: [0, 0, 0, 0], text: "Il 15/03/2026 alle 18:30 ho speso 34,50 € al mercato." },
  { label: ["Domanda", "A question"], vec: [0, 0, 0, 0], text: "Scusa, mi passi il sale? Ti va di prendere un caffè dopo il lavoro?" },
  { label: ["Tristezza", "Sadness"], vec: [0, 0, 1, 0], text: "Ho aspettato tutta la sera, ma il telefono non ha squillato." },
  { label: ["Rabbia", "Anger"], vec: [0, 1, 0, 0], text: "Sono due ore che aspetto, è inaccettabile!" },
  { label: ["Paura", "Fear"], vec: [0, 0, 0, 1], text: "C'è qualcuno dietro la porta, l'ho sentito respirare." },
  { label: ["Gioia", "Joy"], vec: [1, 0, 0, 0], text: "Che sorpresa meravigliosa, non me l'aspettavo proprio!" },
  { label: ["Nostalgia (miscela)", "Nostalgia (a mix)"], vec: [0.35, 0, 0.72, 0], text: "Le foto di quell'estate mi tornano sempre in mente quando tramonta il sole." },
  { label: ["Urgenza (miscela)", "Urgency (a mix)"], vec: [0, 0.55, 0, 0.75], text: "Chiudi la porta a chiave, presto! Non c'è tempo da perdere!" },
  { label: ["Racconto breve", "A short story"], vec: [0, 0, 0.30, 0.45], text: "Pioveva senza sosta da almeno tre ore quando ho sentito un rumore strano provenire dalle scale di legno. Mi sono fermata vicino alla finestra, ma fuori la strada era completamente vuota." },
  { label: ["Doppie e suoni", "Double consonants"], vec: [0, 0, 0, 0], text: "Il gatto dorme tranquillo sul divano, mentre fuori soffia una brezza leggera tra gli alberi." },
];

const EMO_PRESETS = [
  { key: "neutral", label: ["Neutra", "Neutral"], vec: [0, 0, 0, 0] },
  { key: "joy", label: ["Gioia", "Joy"], vec: [1, 0, 0, 0] },
  { key: "sadness", label: ["Tristezza", "Sadness"], vec: [0, 0, 1, 0] },
  { key: "anger", label: ["Rabbia", "Anger"], vec: [0, 1, 0, 0] },
  { key: "fear", label: ["Paura", "Fear"], vec: [0, 0, 0, 1] },
  { key: "blend", id: "angoscia", label: ["Angoscia", "Anguish"], vec: [0, 0, 0.65, 0.65] },
  { key: "blend", id: "nostalgia", label: ["Nostalgia", "Nostalgia"], vec: [0.35, 0, 0.72, 0] },
  { key: "blend", id: "panico", label: ["Panico", "Panic"], vec: [0, 0.60, 0, 0.75] },
];
const EMO_NAMES = () => t(["gioia", "rabbia", "tristezza", "paura"], ["joy", "anger", "sadness", "fear"]);
const L = (pair) => t(pair[0], pair[1]);

const settings = { speed: 1, pitch: 1, melody: "mean", temperature: 1.15, seed: 0, emotion: [0, 0, 0, 0], intensity: 1.0 };
let aria = null;
let lastResult = null;
let stemUrls = { full: null, comb: null, noise: null };
let activeStem = "full";
let busy = false;

// The hero: the wind, the words that appear as Aria says them, the emotion mode
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const wind = new Wind($("wind"), { reducedMotion });
let emotionMode = "auto"; // "auto" = the emotion Aria reads in the text · "manual" = the pad / the chips
let voiceFrames = null;   // per 10 ms frame: { amp, pitch } for the wind
let wordTimeline = [];    // { el, startSec, endSec }
let moodVec = [0, 0, 0, 0];

const HERO_MOODS = [
  { key: "auto", label: ["Dal testo", "From the text"], vec: null, title: ["Aria sceglie l’emozione leggendo le parole", "Aria picks the emotion by reading the words"] },
  { key: "neutral", label: ["Neutra", "Neutral"], vec: [0, 0, 0, 0] },
  { key: "joy", label: ["Gioia", "Joy"], vec: [1, 0, 0, 0] },
  { key: "sadness", label: ["Tristezza", "Sadness"], vec: [0, 0, 1, 0] },
  { key: "anger", label: ["Rabbia", "Anger"], vec: [0, 1, 0, 0] },
  { key: "fear", label: ["Paura", "Fear"], vec: [0, 0, 0, 1] },
];

function isDark() { return document.documentElement.dataset.theme === "dark"; }

let lastStatus = null; // the status line, as a function of the language
function labelMood(b, m) {
  b.title = m.title ? L(m.title) : t(`Fai parlare Aria con ${L(m.label).toLowerCase()}`, `Make Aria speak with ${L(m.label).toLowerCase()}`);
  b.innerHTML = `<span class="sw"></span>${L(m.label)}`;
}
function showTiming() {
  const r = lastResult;
  if (!r) return;
  const seconds = r.wave.length / r.sr, rtf = (seconds * 1000) / Math.max(1, r.ms.total);
  const melTag = settings.melody === "painter" ? t(" · melodia disegnata", " · drawn melody") : "";
  const emoTag = r.emotionInfo
    ? ` · ${emotionMode === "auto" ? describeReading(r.emotionInfo) : describeEmotionVector(r.emotionInfo.vector)}`
    : "";
  $("timing").textContent = `${num(seconds, 1)} s ${t("in", "in")} ${Math.round(r.ms.total)} ms · ${rtf.toFixed(0)}× ${t("tempo reale", "real time")}${emoTag}${melTag}`;
}

function setMood(vec) {
  moodVec = vec ? vec.slice() : [0, 0, 0, 0];
  wind.setEmotion(moodVec);
  document.documentElement.style.setProperty("--mood", moodRGB(moodVec, isDark()));
}

function markHeroMood() {
  for (const b of $("moods").querySelectorAll("button")) {
    const m = HERO_MOODS.find((x) => x.key === b.dataset.key);
    const on = emotionMode === "auto" ? m.key === "auto" : m.vec && sameVec(settings.emotion, m.vec);
    b.setAttribute("aria-pressed", on);
  }
}

const player = $("player");

// --- Theme toggle (Light airy default, Dark aurora optional) --------------------------------

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  $("icon-moon").style.display = theme === "dark" ? "none" : "block";
  $("icon-sun").style.display = theme === "dark" ? "block" : "none";
  try { localStorage.setItem("aria-theme", theme); } catch {}
  emoMesh?.draw();
  story?.theme();
  if (typeof heroViz !== "undefined") heroViz.request();
  if (typeof wind !== "undefined") {
    document.documentElement.style.setProperty("--mood", moodRGB(moodVec, theme === "dark"));
    for (const b of document.querySelectorAll("#moods button")) {
      const m = HERO_MOODS.find((x) => x.key === b.dataset.key);
      b.style.setProperty("--c", moodRGB(m.vec || [0, 0, 0, 0], theme === "dark"));
    }
  }
}

// --- Visualizers ----------------------------------------------------------------------------

function seekToFraction(frac) {
  if (!lastResult) return;
  const dur = (isFinite(player.duration) && player.duration > 0)
    ? player.duration
    : lastResult.wave.length / lastResult.sr;
  const target = Math.max(0, Math.min(dur, frac * dur));
  if (isFinite(player.duration) && player.duration > 0) player.currentTime = target;
  updatePlaybackUI(target);
}

const heroViz = new HeroWaveform($("hero-wave"), { onSeek: seekToFraction });
let emoMesh = null;
const story = new Story($("story"), {
  reducedMotion,
  onListen: () => {
    if (!lastResult) return;
    if (activeStem !== "full") return playStem("full");
    player.currentTime = 0;
    player.play().catch(() => {});
  },
  onNeedEmotions: () => computeEmotions(),
});

const savedTheme = (() => { try { return localStorage.getItem("aria-theme"); } catch { return null; } })();
applyTheme(savedTheme || "light");
$("theme-toggle").onclick = () => {
  applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
};

// --- Playback synchronization across Hero + Stages 1, 2, 3, 4 -------------------------------

function fmtTime(sec) {
  if (!isFinite(sec) || sec < 0) sec = 0;
  const m = Math.floor(sec / 60);
  const s = (sec % 60).toFixed(1).padStart(4, "0");
  return `${m}:${s}`;
}

function setPlayIcon(playing) {
  $("ic-play").style.display = playing ? "none" : "block";
  $("ic-pause").style.display = playing ? "block" : "none";
}

function updatePlaybackUI(overrideSec = null) {
  if (!lastResult) return;
  const dur = (isFinite(player.duration) && player.duration > 0)
    ? player.duration
    : lastResult.wave.length / lastResult.sr;
  const cur = overrideSec !== null ? overrideSec : (player.currentTime || 0);
  const frac = dur > 0 ? Math.max(0, Math.min(1, cur / dur)) : 0;
  const playing = !player.paused && !player.ended;

  heroViz.setProgress(frac, playing);
  story.setTime(cur, dur, playing);
  $("time-readout").textContent = `${fmtTime(cur)} / ${fmtTime(dur)}`;

  // Frame index (10 ms per frame)
  const T = lastResult.f0.length;
  const frame = Math.min(T - 1, Math.max(0, Math.floor(cur * 100)));

  // The hero: the wind follows the voice, the words appear as they are said
  if (voiceFrames) {
    const v = voiceFrames[frame] || { amp: 0, pitch: 0 };
    wind.setVoice(playing ? { amp: v.amp, pitch: v.pitch, voiced: lastResult.voiced[frame] > 0.5 } : {});
  }
  const segment = (lastResult.emotionTimeline || []).find((c) => frame >= c.start && frame < c.end);
  if (playing && segment && segment.vector && emotionMode === "auto" && !sameVec(segment.vector, moodVec)) setMood(segment.vector);
  let nowWord = null;
  for (const w of wordTimeline) {
    const on = !playing && overrideSec === null ? true : cur >= w.startSec - 0.05;
    w.el.classList.toggle("on", on);
    w.el.classList.remove("now");
    if (cur >= w.startSec && cur < w.endSec) nowWord = w.el;
  }
  if (nowWord && playing) {
    nowWord.classList.add("now");
    const box = $("hero-words");
    box.scrollTop = Math.max(0, nowWord.offsetTop - box.offsetTop - box.clientHeight + nowWord.offsetHeight + 4);
  }
}

function syncLoop() {
  if (!player.paused && !player.ended) {
    updatePlaybackUI();
    requestAnimationFrame(syncLoop);
  }
}

player.addEventListener("play", () => {
  setPlayIcon(true);
  requestAnimationFrame(syncLoop);
});
player.addEventListener("pause", () => {
  setPlayIcon(false);
  wind.setVoice({});
  updatePlaybackUI();
});
player.addEventListener("ended", () => {
  setPlayIcon(false);
  wind.setVoice({});
  for (const w of wordTimeline) { w.el.classList.add("on"); w.el.classList.remove("now"); }
  heroViz.setProgress(1, false);
  story.setTime(0, 0, false);
});

$("play-toggle").onclick = () => {
  if (!lastResult) return;
  if (activeStem !== "full") playStem("full");
  else if (player.paused || player.ended) {
    if (player.ended) player.currentTime = 0;
    player.play().catch(() => {});
  } else {
    player.pause();
  }
};

// --- Stage 5: Educational stem playback (comb / noise / full) -------------------------------

function playStem(which) {
  if (!stemUrls[which]) return;
  activeStem = which;
  for (const k of ["comb", "noise", "full"]) {
    $(`hear-${k}`).setAttribute("aria-pressed", k === which);
  }
  player.src = stemUrls[which];
  player.currentTime = 0;
  player.play().catch(() => {});
}
$("hear-comb").onclick = () => playStem("comb");
$("hear-noise").onclick = () => playStem("noise");
$("hear-full").onclick = () => playStem("full");

// --- Stage 3: Optional alternative melody (Flow Matching painter) ---------------------------

$("alt-melody").onclick = () => {
  settings.melody = "painter";
  settings.seed += 1;
  $("std-melody").style.display = "inline-flex";
  speak();
};
$("std-melody").onclick = () => {
  settings.melody = "mean";
  $("std-melody").style.display = "none";
  speak();
};

// --- Interactive 2D Emotion Mesh (enabled when FiLM ONNX model is loaded) -------------------

function describeEmotionVector(vec) {
  const active = vec
    .map((v, i) => ({ name: EMO_NAMES()[i], v }))
    .filter((x) => x.v >= 0.05)
    .sort((a, b) => b.v - a.v);
  if (!active.length) return t("neutra", "neutral");
  return active.map((x) => `${x.name} ${Math.round(x.v * 100)}%`).join(" + ");
}

// In automatic mode: what the word reader saw in the (last) sentence, neutral included.
function describeReading(info) {
  if (info.reader !== "words" || !info.probs) return describeEmotionVector(info.vector);
  const names = t({ neutral: "neutra", joy: "gioia", anger: "rabbia", sadness: "tristezza", fear: "paura" },
    { neutral: "neutral", joy: "joy", anger: "anger", sadness: "sadness", fear: "fear" });
  return Object.entries(info.probs)
    .sort((a, b) => b[1] - a[1])
    .filter(([, p], i) => i === 0 || p >= 0.1)
    .map(([c, p]) => `${names[c]} ${Math.round(p * 100)}%`)
    .join(" · ");
}

function sameVec(a, b) {
  return a.every((v, i) => Math.abs(v - b[i]) < 0.06);
}

function syncEmotionUI(vec, { updateMesh = false, source = "refresh" } = {}) {
  // source: "user" (pad, chips, presets: manual mode) · "model" (what Aria read in the text) · "refresh"
  if (source === "user") emotionMode = "manual";
  if (source !== "refresh") setMood(vec);
  settings.emotion = vec.slice();
  if (updateMesh && emoMesh) emoMesh.setVector(vec);
  markHeroMood();

  const ids = ["joy", "anger", "sadness", "fear"];
  ids.forEach((id, i) => {
    const pct = Math.round(vec[i] * 100);
    $(`v-${id}`).textContent = `${pct}%`;
    $(`b-${id}`).style.width = `${pct}%`;
  });

  const isNeutral = vec.every((v) => v < 0.05);
  $("intensity").disabled = isNeutral;
  $("intensity-wrap").style.opacity = isNeutral ? "0.45" : "1";

  const label = describeEmotionVector(vec);
  $("emo-detected").textContent = isNeutral
    ? t("neutra", "neutral")
    : `${label}${settings.intensity !== 1 ? ` · ${t("intensità", "strength")} ${num(settings.intensity, 1)}×` : ""}`;

  // Light up FiLM badges on Stages 02, 03, 04 when an emotion is modulating the network
  for (const sid of ["film-s2", "film-s3", "film-s4"]) {
    const chip = $(sid);
    if (!chip) continue;
    chip.classList.toggle("on", !isNeutral);
    chip.textContent = isNeutral ? "FiLM" : `FiLM · ${label}`;
  }

  // Highlight matching quick preset pill (if any)
  for (const btn of $("emo-pills").querySelectorAll("button")) {
    const pv = btn.dataset.vec.split(",").map(Number);
    btn.setAttribute("aria-pressed", sameVec(vec, pv));
  }
}

function setupEmotions() {
  if (!aria?.hasFilmEmotions) {
    return;
  }
  const card = $("emotions-card");
  const pills = $("emo-pills");
  card.hidden = false;
  pills.innerHTML = "";

  emoMesh = new EmotionMesh($("emotion-mesh"), {
    onChange: (vec) => syncEmotionUI(vec, { source: "user" }),
    onCommit: (vec) => { syncEmotionUI(vec, { source: "user" }); if (lastResult) speak(); },
  });
  emoMesh.names = meshNames();
  if (window.matchMedia("(pointer: coarse)").matches) // on touch screens the hint speaks of taps
    document.querySelectorAll(".mesh-hint [data-l]").forEach((s) => {
      s.textContent = s.textContent.replace("doppio clic", "doppio tocco").replace("double-click", "double-tap");
    });

  for (const p of EMO_PRESETS) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = L(p.label);
    b.dataset.emo = p.key;
    b.dataset.vec = p.vec.join(",");
    b.onclick = () => {
      syncEmotionUI(p.vec, { updateMesh: true, source: "user" });
      if (lastResult) speak();
    };
    pills.append(b);
  }

  // the hero's emotion chips: "from the text" (default) or one emotion
  const moods = $("moods");
  moods.innerHTML = "";
  for (const m of HERO_MOODS) {
    const b = document.createElement("button");
    b.type = "button";
    b.dataset.key = m.key;
    b.style.setProperty("--c", moodRGB(m.vec || [0, 0, 0, 0], isDark()));
    labelMood(b, m);
    b.onclick = () => {
      if (m.key === "auto") {
        emotionMode = "auto";
        markHeroMood();
      } else {
        syncEmotionUI(m.vec, { updateMesh: true, source: "user" });
      }
      if (lastResult || $("text").value.trim()) speak();
    };
    moods.append(b);
  }
  markHeroMood();

  const inp = $("intensity"), out = $("intensity-v");
  const show = () => {
    settings.intensity = parseFloat(inp.value);
    out.textContent = `${settings.intensity.toFixed(1)}×`;
    syncEmotionUI(settings.emotion);
  };
  inp.addEventListener("input", show);
  inp.addEventListener("change", () => {
    if (lastResult && settings.emotion.some((v) => v >= 0.05)) speak();
  });
  show();
  syncEmotionUI(settings.emotion, { updateMesh: true });
  markHeroMood();
  requestAnimationFrame(() => emoMesh?.draw());
}

function renderEmotionReadout(emotionInfo) {
  if (!emotionInfo) return;
  syncEmotionUI(emotionInfo.vector, { updateMesh: emotionMode === "auto", source: emotionMode === "auto" ? "model" : "refresh" });
  if (emotionMode === "auto" && emotionInfo.reader === "words") {
    $("emo-detected").textContent = `${t("Letto nelle parole", "Read in the words")}: ${describeReading(emotionInfo)}`;
  }
}

// --- Subtle speed / pitch tweaks ------------------------------------------------------------

for (const [id, key, fmt] of [["speed", "speed", (v) => `${v.toFixed(2)}×`], ["pitch", "pitch", (v) => `${v.toFixed(2)}×`]]) {
  const inp = $(id), out = $(`${id}-v`);
  const show = () => { settings[key] = parseFloat(inp.value); out.textContent = fmt(settings[key]); };
  inp.addEventListener("input", show);
  inp.addEventListener("change", () => { if (lastResult) speak(); });
  show();
}

// --- Example pills, randomizer & shortcut ---------------------------------------------------

const exampleButtons = [];
function selectExample(idx) {
  const ex = EXAMPLES[idx];
  $("text").value = ex.text;
  exampleButtons.forEach((btn, i) => btn.classList.toggle("active-ex", i === idx));
  if (ex.vec && aria?.hasFilmEmotions && emotionMode === "manual") syncEmotionUI(ex.vec, { updateMesh: true, source: "user" });
  window.scrollTo({ top: 0, behavior: reducedMotion ? "auto" : "smooth" });
  speak();
}

EXAMPLES.forEach((ex, idx) => {
  const b = document.createElement("button");
  b.type = "button";
  b.innerHTML = `<span class="ex-k"></span><span class="ex-t"></span>`;
  b.querySelector(".ex-k").textContent = L(ex.label);
  b.querySelector(".ex-t").textContent = ex.text;
  b.onclick = () => selectExample(idx);
  exampleButtons.push(b);
  $("examples").append(b);
});

let lastRandomIdx = -1;
$("shuffle-example").onclick = () => {
  let idx;
  do { idx = Math.floor(Math.random() * EXAMPLES.length); } while (idx === lastRandomIdx && EXAMPLES.length > 1);
  lastRandomIdx = idx;
  selectExample(idx);
};
$("speak").onclick = () => speak();
$("text").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); speak(); }
});

// --- Sharing: a link that reopens the page with the same sentence, emotion, speed and pitch -------

function shareLink() {
  const q = new URLSearchParams();
  q.set("t", $("text").value.trim());
  if (emotionMode === "manual") q.set("e", settings.emotion.map((v) => v.toFixed(2)).join(","));
  if (settings.speed !== 1) q.set("s", String(settings.speed));
  if (settings.pitch !== 1) q.set("p", String(settings.pitch));
  return `${location.origin}${location.pathname}#${q.toString()}`;
}

$("share").onclick = async () => {
  const url = shareLink(), b = $("share"), label = b.innerHTML;
  try { await navigator.clipboard.writeText(url); b.textContent = t("✓ Link copiato", "✓ Link copied"); }
  catch { window.prompt(t("Copia questo link:", "Copy this link:"), url); }
  b.classList.add("done");
  setTimeout(() => { b.innerHTML = label; b.classList.remove("done"); }, 2200);
};

// opened from a shared link: the sentence and the settings come from the address
function fromLink() {
  if (!location.hash.includes("t=")) return false;
  const q = new URLSearchParams(location.hash.slice(1));
  const text = (q.get("t") || "").slice(0, 600);
  if (!text.trim()) return false;
  $("text").value = text;
  const e = (q.get("e") || "").split(",").map(Number);
  if (e.length === 4 && e.every((v) => v >= 0 && v <= 1)) { emotionMode = "manual"; settings.emotion = e; }
  for (const [key, id] of [["s", "speed"], ["p", "pitch"]]) {
    const v = parseFloat(q.get(key));
    const inp = $(id);
    if (v >= parseFloat(inp.min) && v <= parseFloat(inp.max)) { inp.value = String(v); inp.dispatchEvent(new Event("input")); }
  }
  return true;
}
const sharedLink = fromLink();

// --- Main Speak Action ----------------------------------------------------------------------

function revokeStems() {
  for (const k of Object.keys(stemUrls)) {
    if (stemUrls[k]) URL.revokeObjectURL(stemUrls[k]);
    stemUrls[k] = null;
  }
}

async function speak({ autoplay = true } = {}) {
  if (!aria || busy) return;
  const text = $("text").value.trim();
  if (!text) return;
  busy = true;
  $("speak").disabled = true;
  $("speak").classList.add("busy");
  $("status").classList.remove("error");
  $("status").innerHTML = `<span class="pulse"></span> ${t("Aria sta prendendo fiato…", "Aria is taking a breath…")}`;
  await new Promise((r) => setTimeout(r, 30)); // let the page show it before the synthesis takes the CPU

  try {
    const r = await aria.speak(text, { ...settings, emotion: emotionMode === "auto" ? "auto" : settings.emotion });
    lastResult = r;
    prepareHero(r, { words: autoplay });
    story.setResult(r);
    revokeStems();
    stemUrls.full = URL.createObjectURL(wavBlob(r.wave, r.sr));
    stemUrls.comb = URL.createObjectURL(wavBlob(r.comb, r.sr));
    stemUrls.noise = URL.createObjectURL(wavBlob(r.noise, r.sr));
    activeStem = "full";

    heroViz.setWave(r.wave);
    renderEmotionReadout(r.emotionInfo);

    $("wave-hint").classList.add("hidden");
    $("play-toggle").disabled = false;
    $("alt-melody").disabled = false;
    for (const k of ["comb", "noise", "full"]) {
      $(`hear-${k}`).disabled = false;
      $(`hear-${k}`).setAttribute("aria-pressed", k === "full");
    }
    $("download").classList.remove("hidden");
    $("download").href = stemUrls.full;
    $("share").classList.remove("hidden");

    const seconds = r.wave.length / r.sr;
    const rtf = (seconds * 1000) / Math.max(1, r.ms.total);
    showTiming();
    if (autoplay) {
      lastStatus = () => t(`${num(seconds, 1)} s di voce in ${num(r.ms.total / 1000, 1)} s · ${rtf.toFixed(0)}× il tempo reale · tutto nel tuo browser`,
        `${num(seconds, 1)} s of voice in ${num(r.ms.total / 1000, 1)} s · ${rtf.toFixed(0)}× real time · all in your browser`);
      $("status").textContent = lastStatus();
    }
    const rtfStat = $("stat-rtf");
    if (rtfStat) { rtfStat.dataset.count = String(Math.round(rtf)); rtfStat.textContent = String(Math.round(rtf)); }

    player.src = stemUrls.full;
    if (autoplay) {
      updatePlaybackUI(0);
      await player.play().catch(() => {});
    }
  } catch (e) {
    $("status").textContent = `${t("Errore", "Error")}: ${e.message}`;
    $("status").classList.add("error");
    console.error(e);
  } finally {
    busy = false;
    $("speak").disabled = false;
    $("speak").classList.remove("busy");
  }
}

// --- The hero: voice features for the wind, the words that appear --------------------------

function prepareHero(r, { words: showWords = true } = {}) {
  // loudness per 10 ms frame (RMS, scaled to the clip's loud parts) and pitch relative to the usual
  const step = Math.round(r.sr / 100), T = r.f0.length;
  const rms = new Float32Array(T);
  for (let t = 0; t < T; t++) {
    let acc = 0;
    const a = t * step, b = Math.min(r.wave.length, a + step);
    for (let i = a; i < b; i++) acc += r.wave[i] * r.wave[i];
    rms[t] = Math.sqrt(acc / Math.max(1, b - a));
  }
  const loud = Float32Array.from(rms).sort()[Math.floor(T * 0.95)] || 1;
  const voicedF0 = r.f0.filter((f, t) => r.voiced[t] > 0.5).sort((x, y) => x - y);
  const median = voicedF0[Math.floor(voicedF0.length / 2)] || 200;
  voiceFrames = Array.from({ length: T }, (_, t) => ({
    amp: Math.min(1, rms[t] / loud),
    pitch: r.voiced[t] > 0.5 ? Math.log2(r.f0[t] / median) : 0,
  }));

  // words: the runs of sounds between pauses, matched with the normalized text's words
  if (!showWords) return;
  const box = $("hero-words");
  box.innerHTML = "";
  box.scrollTop = 0;
  wordTimeline = [];
  const PAUSE = new Set(["|", ",", ";", ":", ".", "!", "?", "…"]);
  const runs = [];
  let frame = 0, cur = null;
  r.phonemes.forEach((ph, i) => {
    const d = r.durations[i] || 0;
    if (PAUSE.has(ph)) { cur = null; }
    else if (!cur) { cur = { start: frame, end: frame + d }; runs.push(cur); }
    else cur.end = frame + d;
    frame += d;
  });
  const words = (r.normalized.normalize("NFC").replaceAll("’", "'").match(/[a-zàáèéìíòóùú']+/giu) || [])
    .map((w) => w.replace(/^'+|'+$/g, "")).filter(Boolean);
  const shown = r.normalized.split(/\s+/).filter(Boolean); // with punctuation, for display
  const display = shown.length === words.length ? shown : words;
  const count = Math.min(runs.length, display.length);
  for (let k = 0; k < count; k++) {
    const el = document.createElement("span");
    el.className = "w";
    el.textContent = display[k];
    box.append(el, " ");
    wordTimeline.push({ el, startSec: runs[k].start * 0.01, endSec: runs[k].end * 0.01 });
  }
  if (emotionMode === "auto") {
    const first = (r.emotionTimeline || []).find((c) => c.vector);
    if (first) setMood(first.vector);
  }
}

// --- The story's last chapter: the same sentence with five emotions ----------------------------

const EMO_VERSIONS = [
  { key: "neutral", label: ["Neutra", "Neutral"], vec: [0, 0, 0, 0] },
  { key: "joy", label: ["Gioia", "Joy"], vec: [1, 0, 0, 0] },
  { key: "sadness", label: ["Tristezza", "Sadness"], vec: [0, 0, 1, 0] },
  { key: "anger", label: ["Rabbia", "Anger"], vec: [0, 1, 0, 0] },
  { key: "fear", label: ["Paura", "Fear"], vec: [0, 0, 0, 1] },
];
const versionAudio = new Audio();
let versionUrls = [];
let computing = false;

function storySentence() {
  // the first sentence of the visitor's text, if short enough; otherwise a sentence that works
  const first = ((lastResult && lastResult.text) || "").split(/(?<=[.!?…])\s+/)[0].trim();
  const n = first.split(/\s+/).filter(Boolean).length;
  return n >= 3 && n <= 14 ? first : "Non posso credere che sia successo davvero.";
}

async function computeEmotions() {
  if (!aria?.hasFilmEmotions || computing) return;
  const text = storySentence();
  if (story.emotions && story.emotions !== "loading" && story.emotions.text === text) return;
  if (busy) { setTimeout(computeEmotions, 400); return; }
  computing = true;
  story.setEmotions("loading");
  try {
    versionUrls.forEach((u) => URL.revokeObjectURL(u));
    versionUrls = [];
    const versions = [];
    for (const v of EMO_VERSIONS) {
      busy = true;
      const r = await aria.speak(text, { ...settings, melody: "mean", emotion: v.vec, intensity: 1 });
      busy = false;
      const url = URL.createObjectURL(wavBlob(r.wave, r.sr));
      versionUrls.push(url);
      versions.push({ key: v.key, labels: v.label, label: L(v.label), f0: r.f0, voiced: r.voiced, seconds: r.wave.length / r.sr, url });
      await new Promise((ok) => setTimeout(ok, 0));
    }
    story.setEmotions({ text, versions, playing: null });
    const box = $("emo-plays");
    box.innerHTML = "";
    for (const v of versions) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "mini-btn";
      b.style.setProperty("--c", EMOTION_COLORS[v.key][isDark() ? 1 : 0]);
      b.innerHTML = `<span class="sw"></span>${v.label}`;
      b.onclick = () => playVersion(v, b);
      box.append(b);
    }
  } finally {
    busy = false;
    computing = false;
  }
}

function playVersion(v, button) {
  player.pause();
  versionAudio.src = v.url;
  versionAudio.currentTime = 0;
  story.emotions.playing = v.key;
  $("emo-plays").querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", b === button));
  setMood(EMO_VERSIONS.find((x) => x.key === v.key).vec);
  versionAudio.play().catch(() => {});
  const tick = () => {
    const playing = !versionAudio.paused && !versionAudio.ended;
    story.setTime(versionAudio.currentTime, v.seconds, playing);
    if (playing) requestAnimationFrame(tick);
    else {
      story.emotions.playing = null;
      $("emo-plays").querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", "false"));
      story.setTime(0, 0, false);
    }
  };
  requestAnimationFrame(tick);
}

// --- Scroll reveal and counting numbers ---------------------------------------------------------

function countUp(el) {
  const target = parseFloat(el.dataset.count || "0"), dec = parseInt(el.dataset.decimals || "0", 10);
  if (reducedMotion || target === 0) return;
  const t0 = performance.now(), dur = 1400;
  const tick = (now) => {
    const k = Math.min(1, (now - t0) / dur), e = 1 - Math.pow(1 - k, 3);
    el.textContent = num(target * e, dec);
    if (k < 1) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

const revealer = new IntersectionObserver((entries) => {
  for (const e of entries) {
    if (!e.isIntersecting) continue;
    e.target.classList.add("in");
    e.target.querySelectorAll(".stat-num").forEach(countUp);
    revealer.unobserve(e.target);
  }
}, { threshold: 0.12, rootMargin: "0px 0px -8% 0px" });
document.querySelectorAll(".reveal").forEach((el) => revealer.observe(el));

// --- Boot -----------------------------------------------------------------------------------

(async () => {
  try {
    const t0 = performance.now();
    aria = await AriaClient.load("model/");
    setupEmotions();
    const sec = ((performance.now() - t0) / 1000).toFixed(1);
    lastStatus = () => t(`Pronta in ${num(parseFloat(sec), 1)} s · tutto gira nel tuo browser`, `Ready in ${sec} s · everything runs in your browser`);
    $("status").textContent = lastStatus();
    $("speak").disabled = false;
    if (sharedLink && emotionMode === "manual") syncEmotionUI(settings.emotion, { updateMesh: true });
    await speak({ autoplay: false }); // fills the story below with the sentence, silently
    if (sharedLink) {
      lastStatus = () => t("Una frase condivisa con te: premi ▶ per ascoltarla", "A sentence shared with you: press ▶ to hear it");
      $("status").textContent = lastStatus();
    }
  } catch (e) {
    $("status").textContent = `${t("Impossibile caricare Aria", "Could not load Aria")}: ${e.message}`;
    $("status").classList.add("error");
    console.error(e);
  }
})();

// --- The language switch: the page's own words change, Aria keeps speaking Italian ---------------

function meshNames() {
  return t({ panic: "panico", fury: "foga", anguish: "angoscia", nostalgia: "nostalgia", anger: "rabbia", sadness: "tristezza", fear: "paura", joy: "gioia" },
    { panic: "panic", fury: "fury", anguish: "anguish", nostalgia: "nostalgia", anger: "anger", sadness: "sadness", fear: "fear", joy: "joy" });
}

function relabel() {
  exampleButtons.forEach((b, i) => { b.querySelector(".ex-k").textContent = L(EXAMPLES[i].label); });
  for (const b of $("emo-pills").querySelectorAll("button")) {
    const p = EMO_PRESETS.find((x) => x.vec.join(",") === b.dataset.vec);
    if (p) b.textContent = L(p.label);
  }
  for (const b of $("moods").querySelectorAll("button")) labelMood(b, HERO_MOODS.find((x) => x.key === b.dataset.key));
  if (story.emotions && story.emotions !== "loading") {
    story.emotions.versions.forEach((v) => { v.label = L(v.labels); });
    $("emo-plays").querySelectorAll("button").forEach((b, i) => { b.innerHTML = `<span class="sw"></span>${story.emotions.versions[i].label}`; });
  }
  if (emoMesh) { emoMesh.names = meshNames(); emoMesh.draw(); }
  if (lastStatus) $("status").textContent = lastStatus();
  if (aria?.hasFilmEmotions) {
    syncEmotionUI(settings.emotion);
    if (lastResult && emotionMode === "auto") renderEmotionReadout(lastResult.emotionInfo);
  }
  showTiming();
  document.querySelectorAll(".finale .stat-num").forEach((el) => { el.textContent = num(parseFloat(el.dataset.count || "0"), parseInt(el.dataset.decimals || "0", 10)); });
  story.relabel();
}

$("lang-toggle").onclick = () => setLang(lang === "it" ? "en" : "it");
onLang(relabel);
