// The page's phonemizer must give exactly the phonemes of Python's (aria.speak.model_phonemes).
// Cases: `uv run python -m aria.web parity` → demo/test/parity.json. Run: node test/text.test.js
import { readFileSync } from "node:fs";
import { modelPhonemes, setLexicon } from "../js/text.js";

const here = new URL(".", import.meta.url);
setLexicon(JSON.parse(readFileSync(new URL("../model/lexicon.json", here), "utf-8")));
const cases = JSON.parse(readFileSync(new URL("parity.json", here), "utf-8"));
let wrong = 0;
for (const { text, phonemes } of cases) {
  let ours;
  try {
    ours = modelPhonemes(text);
  } catch (e) {
    ours = [`ERROR ${e.message}`];
  }
  if (ours.join(" ") !== phonemes.join(" ")) {
    wrong += 1;
    if (wrong <= 15) console.log(`✗ ${text}\n   python: ${phonemes.join(" ")}\n   js:     ${ours.join(" ")}`);
  }
}
console.log(`${cases.length - wrong}/${cases.length} sentences identical`);
process.exit(wrong ? 1 : 0);
