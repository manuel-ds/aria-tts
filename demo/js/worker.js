// Aria in a Web Worker: the model and the synthesizer run here, so the page never freezes while
// Aria speaks (each sentence is a few hundred ms of computation: on the page's own thread that is a
// visible stutter, worst on slower machines and inside the Hugging Face frame).
import * as ortModule from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.min.mjs";

self.ort = ortModule; // aria.js uses the global `ort`, as on the page
ortModule.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
const { Aria } = await import("./aria.js?v=5");

let aria = null;
self.onmessage = async ({ data: { id, cmd, args } }) => {
  try {
    if (cmd === "load") {
      aria = await Aria.load(args.base);
      self.postMessage({ id, ok: true, value: { info: aria.info, hasEmotions: aria.hasEmotions, hasFilmEmotions: aria.hasFilmEmotions } });
    } else if (cmd === "speak") {
      const r = await aria.speak(args.text, args.opts);
      self.postMessage({ id, ok: true, value: r }, [r.wave.buffer, r.comb.buffer, r.noise.buffer]);
    }
  } catch (e) {
    self.postMessage({ id, ok: false, error: e.message });
  }
};
self.postMessage({ id: 0, ok: true, value: "ready" });
