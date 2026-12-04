// The page's handle on Aria: the same interface as the Aria class (load, speak, hasFilmEmotions),
// with the work done in js/worker.js. Browsers without module workers fall back to the page thread.
let nextId = 1;

export class AriaClient {
  static async load(base = "model/") {
    try {
      const worker = new Worker(new URL("./worker.js?v=1", import.meta.url), { type: "module" });
      const client = new AriaClient(worker);
      await client.ready;
      Object.assign(client, await client.call("load", { base: new URL(base, location.href).href }));
      return client;
    } catch (e) {
      console.warn("Aria: no worker, running on the page thread", e);
      const ortModule = await import("https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.min.mjs");
      window.ort = ortModule;
      ortModule.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
      const { Aria } = await import("./aria.js?v=5");
      return Aria.load(base);
    }
  }

  constructor(worker) {
    this.worker = worker;
    this.pending = new Map();
    this.ready = new Promise((ok, fail) => {
      this.pending.set(0, { ok, fail });
      worker.onerror = (e) => { for (const p of this.pending.values()) p.fail(new Error(e.message || "worker error")); };
    });
    worker.onmessage = ({ data: { id, ok, value, error } }) => {
      const p = this.pending.get(id);
      if (!p) return;
      this.pending.delete(id);
      ok ? p.ok(value) : p.fail(new Error(error));
    };
  }

  call(cmd, args) {
    const id = nextId++;
    return new Promise((ok, fail) => {
      this.pending.set(id, { ok, fail });
      this.worker.postMessage({ id, cmd, args });
    });
  }

  speak(text, opts = {}) {
    return this.call("speak", { text, opts });
  }
}
