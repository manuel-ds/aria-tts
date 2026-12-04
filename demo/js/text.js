// From Italian text to the model's phonemes: the same rules as src/aria/normalize.py,
// letters.py, stress.py and phonemes.py. The dictionaries come from src/aria/resources through
// lexicon.json (written by `python -m aria.web export`), so there is a single source of truth.
//
// Python's regular expressions treat accented letters (è, ò…) as word characters; JavaScript's
// \b and \w don't. So every word boundary here is written by hand with Unicode classes.

const W = "[\\p{L}\\p{N}_]"; // a word character, as Python's \w
const START = `(?<!${W})`; // Python's \b before a word
const END = `(?!${W})`; // Python's \b after a word

let LEX = null; // { stress: {...}, imperatives: {...}, foreign: [[word, reading], ...], verbs: [...] }
let FOREIGN_RE = null;
export function setLexicon(lexicon) {
  LEX = lexicon;
  const words = LEX.foreign.map(([w]) => w).sort((a, b) => b.length - a.length);
  FOREIGN_RE = new RegExp(`(?<![\\p{L}\\p{N}_-])(${words.map(escape).join("|")})(?![\\p{L}\\p{N}_-])`, "giu");
  LEX.foreignMap = Object.fromEntries(LEX.foreign);
  LEX.verbSet = new Set(LEX.verbs || []);
}

function escape(s) {
  return s.replace(/[.*+?^${}()|[\]\\/]/g, "\\$&"); // not "-": with the "u" flag "\-" is an error outside [...]
}

// --- letters ----------------------------------------------------------------------------------

const VOWELS = new Set("aeiou");
const ACCENTED = {
  "à": ["a", "a"], "á": ["a", "a"], "è": ["e", "ɛ"], "é": ["e", "e"], "ì": ["i", "i"], "í": ["i", "i"],
  "ò": ["o", "ɔ"], "ó": ["o", "o"], "ù": ["u", "u"], "ú": ["u", "u"],
};
const WITH_ACCENT = { a: "à", e: "é", i: "ì", o: "ó", u: "ù" };
const normalizeLetters = (s) => s.normalize("NFC").toLowerCase();
const stripAccents = (s) => [...s].map((ch) => (ACCENTED[ch] ? ACCENTED[ch][0] : ch)).join("");
const hasAccent = (s) => [...s].some((ch) => ACCENTED[ch]);

const NUMBER_PIECES = [
  "uno", "un", "due", "tre", "quattro", "cinque", "sei", "sette", "otto", "nove",
  "dieci", "undici", "dodici", "tredici", "quattordici", "quindici", "sedici",
  "diciassette", "diciotto", "diciannove",
  "venti", "vent", "trenta", "trent", "quaranta", "quarant", "cinquanta", "cinquant",
  "sessanta", "sessant", "settanta", "settant", "ottanta", "ottant", "novanta", "novant",
  "cento", "cent", "mille", "mila", "milione", "milioni", "miliardo", "miliardi",
];

function numberPieces(word) {
  word = stripAccents(normalizeLetters(word));
  const fromHere = new Map([[word.length, []]]);
  for (let i = word.length - 1; i >= 0; i--) {
    for (const piece of NUMBER_PIECES) {
      if (word.startsWith(piece, i) && fromHere.has(i + piece.length)) {
        fromHere.set(i, [piece, ...fromHere.get(i + piece.length)]);
        break;
      }
    }
  }
  return fromHere.get(0) ?? null;
}

// --- numbers in words (normalize.py) -----------------------------------------------------------

const UNITS = [
  "zèro", "ùno", "dùe", "tré", "quàttro", "cìnque", "sèi", "sètte", "òtto", "nòve",
  "dièci", "ùndici", "dódici", "trédici", "quattórdici", "quìndici", "sédici",
  "diciassètte", "diciòtto", "diciannòve",
];
const TENS = { 2: "vénti", 3: "trénta", 4: "quarànta", 5: "cinquànta", 6: "sessànta", 7: "settànta", 8: "ottànta", 9: "novànta" };
const ORDINALS = ["", "prìmo", "secóndo", "tèrzo", "quàrto", "quìnto", "sèsto", "sèttimo", "ottàvo", "nòno", "dècimo"];
const MONTHS = ["gennàio", "febbràio", "màrzo", "aprìle", "màggio", "giùgno", "lùglio", "agósto", "settèmbre", "ottóbre", "novèmbre", "dicèmbre"];
const ELIDING = new Set([...Object.values(TENS), "cènto"]);

function join(components) {
  const pieces = [];
  components.forEach((p, k) => {
    let piece = p;
    const last = k === components.length - 1;
    const following = last ? "" : stripAccents(components[k + 1]);
    if (ELIDING.has(piece) && (following[0] === "u" || following[0] === "o")) {
      if (piece !== "cènto" || following.startsWith("ottant")) piece = piece.slice(0, -1);
    }
    pieces.push(last ? piece : stripAccents(piece));
  });
  return pieces.join("");
}

function belowHundred(n) {
  if (n < 20) return [UNITS[n]];
  const tens = Math.floor(n / 10), units = n % 10;
  return [TENS[tens], ...(units ? [UNITS[units]] : [])];
}

function belowThousand(n) {
  const hundreds = Math.floor(n / 100), rest = n % 100;
  const pieces = [];
  if (hundreds) pieces.push(...(hundreds === 1 ? ["cènto"] : [UNITS[hundreds], "cènto"]));
  if (rest) pieces.push(...belowHundred(rest));
  return pieces;
}

export function number(n) {
  if (n === 0) return UNITS[0];
  if (n < 0) return "méno " + number(-n);
  const words = [];
  for (const [value, one, many] of [[1e9, "un miliàrdo", "miliàrdi"], [1e6, "un milióne", "milióni"]]) {
    const items = Math.floor(n / value);
    n = n % value;
    if (items) words.push(items === 1 ? one : `${number(items)} ${many}`);
  }
  const thousands = Math.floor(n / 1000), rest = n % 1000;
  const pieces = [];
  if (thousands === 1) pieces.push("mìlle");
  else if (thousands) pieces.push(...belowThousand(thousands), "mìla");
  if (rest) pieces.push(...belowThousand(rest));
  if (pieces.length) words.push(join(pieces));
  return words.join(" ");
}

function ordinal(n, female = false) {
  let word;
  if (n <= 10) word = ORDINALS[n];
  else {
    const base = stripAccents(number(n));
    word = (base.endsWith("tre") || base.endsWith("sei") ? base : base.slice(0, -1)) + "èsimo";
  }
  return female ? word.slice(0, -1) + "a" : word;
}

const NUM = "\\d{1,3}(?:\\.\\d{3})+(?:,\\d+)?|\\d+(?:,\\d+)?";
const integer = (text) => (text ? parseInt(text.replaceAll(".", ""), 10) : 0);

function numberInWords(text) {
  const [whole, decimals = ""] = splitOnce(text, ",");
  if (whole.length >= 10 && !whole.includes(".")) return [...whole].map((c) => UNITS[+c]).join(" ");
  let words = number(integer(whole));
  if (decimals) {
    words += decimals.startsWith("0") ? " vìrgola " + [...decimals].map((c) => UNITS[+c]).join(" ") : " vìrgola " + number(parseInt(decimals, 10));
  }
  return words;
}

function splitOnce(text, sep) {
  const i = text.indexOf(sep);
  return i < 0 ? [text] : [text.slice(0, i), text.slice(i + 1)];
}

function money(text, one, many) {
  const [whole, cent = ""] = splitOnce(text, ",");
  const units = integer(whole);
  const cents = cent ? parseInt((cent + "0").slice(0, 2), 10) : 0;
  const parts = [];
  if (units) parts.push(units === 1 ? `un ${one}` : `${number(units)} ${many}`);
  if (cents) parts.push(units ? `e ${number(cents)}` : cents === 1 ? "un centèsimo" : `${number(cents)} centèsimi`);
  return parts.join(" ") || `zèro ${many}`;
}

function date(m0, d, mo, y) {
  const day = parseInt(d, 10), month = parseInt(mo, 10);
  if (!(day >= 1 && day <= 31 && month >= 1 && month <= 12)) return m0;
  const words = [day === 1 ? "prìmo" : number(day), MONTHS[month - 1]];
  if (y) words.push(number(parseInt(y, 10)));
  return words.join(" ");
}

function time(h, m) {
  const hours = parseInt(h, 10), minutes = parseInt(m, 10);
  const hoursWord = hours === 1 ? "ùna" : number(hours);
  return minutes === 0 ? hoursWord : `${hoursWord} e ${number(minutes)}`;
}

const LETTER_NAMES = {
  A: "à", B: "bì", C: "cì", D: "dì", E: "é", F: "èffe", G: "gì", H: "àcca", I: "ì", J: "ì lùnga", K: "càppa",
  L: "èlle", M: "èmme", N: "ènne", O: "ò", P: "pì", Q: "cù", R: "èrre", S: "èsse", T: "tì", U: "ù", V: "vù",
  W: "dóppia vù", X: "ìcs", Y: "ìpsilon", Z: "zèta",
};
const SPECIAL_ACRONYMS = { OK: "okèi", TV: "tivù" };
const ONSETS = new Set("pr tr br dr cr gr fr pl bl cl gl fl sp st sc sm sn sl sv sb sd sg".split(" "));

function readsAsWord(acronym) {
  const s = acronym.toLowerCase();
  const v = (c) => "aeiou".includes(c);
  if (s.length < 3 || ![...s].some(v)) return false;
  const groups = s.match(/[^aeiou]+/g) || [];
  if (groups.some((g) => g.length >= 3)) return false;
  if (!v(s[0]) && !v(s[1]) && !ONSETS.has(s.slice(0, 2))) return false;
  return !(!v(s[s.length - 1]) && groups[groups.length - 1].length >= 2);
}

function acronym(a) {
  if (SPECIAL_ACRONYMS[a]) return SPECIAL_ACRONYMS[a];
  if (readsAsWord(a)) return a.toLowerCase();
  return [...a].map((c) => LETTER_NAMES[c]).join(" ");
}

function roman(r) {
  const values = { I: 1, V: 5, X: 10 };
  let total = 0, maximum = 0;
  for (const c of [...r].reverse()) {
    const v = values[c];
    total += v < maximum ? -v : v;
    maximum = Math.max(maximum, v);
  }
  const right = "X".repeat(Math.floor(total / 10)) + ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX"][total % 10];
  return right === r ? ordinal(total) : r;
}

const ABBREVIATIONS = [
  ["dott.ssa", "dottoréssa"], ["prof.ssa", "professoréssa"], ["sig.ra", "signóra"], ["dott.", "dottór"],
  ["prof.", "professór"], ["sigg.", "signóri"], ["sig.", "signór"], ["avv.", "avvocàto"], ["ing.", "ingegnère"],
  ["ecc.", "eccètera"], ["es.", "esèmpio"], ["pag.", "pàgina"], ["tel.", "telèfono"], ["n.", "nùmero"],
  ["km/h", "chilòmetri all'óra"], ["km", "chilòmetri"], ["kg", "chìli"], ["cm", "centìmetri"], ["mm", "millìmetri"],
];
const ABBREVIATIONS_MAP = Object.fromEntries(ABBREVIATIONS);
const ABBREVIATIONS_RE = new RegExp(`(?<!${W})(${ABBREVIATIONS.map(([a]) => escape(a)).join("|")})(?!${W})`, "giu");
const SYMBOLS = [["&", " e "], ["@", " chiocciola "], ["+", " più "], ["=", " uguale "]];
const WRITTEN_MONTHS = "gennaio|febbraio|marzo|aprile|maggio|giugno|luglio|agosto|settembre|ottobre|novembre|dicembre";

const SUBSTITUTIONS = [
  [new RegExp(`€\\s?(${NUM})|(${NUM})\\s?(?:€|${START}euro${END})`, "giu"), (m, a, b) => money(a || b, "èuro", "èuro")],
  [new RegExp(`\\$\\s?(${NUM})|(${NUM})\\s?\\$`, "gu"), (m, a, b) => money(a || b, "dòllaro", "dòllari")],
  [new RegExp(`(${NUM})\\s?%`, "gu"), (m, a) => numberInWords(a) + " per cènto"],
  [new RegExp(`(${NUM})\\s?°\\s?C${END}`, "gu"), (m, a) => numberInWords(a) + " gràdi"],
  [new RegExp(`${START}(\\d{1,2})/(\\d{1,2})(?:/(\\d{4}|\\d{2}))?${END}`, "gu"), (m, d, mo, y) => date(m, d, mo, y)],
  [new RegExp(`${START}([01]?\\d|2[0-4])[:.]([0-5]\\d)${END}`, "gu"), (m, h, mi) => time(h, mi)],
  [new RegExp(`${START}(\\d+)\\s?([°ºª])`, "gu"), (m, n, s) => ordinal(parseInt(n, 10), s === "ª")],
  [new RegExp(`${START}1(?=\\s+(?:${WRITTEN_MONTHS})${END})`, "giu"), () => "prìmo"],
  [/(^|\s)-(?=\d)/gu, (m, a) => a + "méno "],
  [new RegExp(`${START}(${NUM})${END}`, "gu"), (m, a) => numberInWords(a)],
  [new RegExp(`${START}[IVX]{2,}${END}`, "gu"), (m) => roman(m)],
  [new RegExp(`${START}[A-Z]{2,6}${END}`, "gu"), (m) => acronym(m)],
];

export function normalizeText(text) {
  text = text.replace(FOREIGN_RE, (m, w) => LEX.foreignMap[w.toLowerCase()]);
  for (const [re, f] of SUBSTITUTIONS) text = text.replace(re, f);
  text = text.replace(ABBREVIATIONS_RE, (m, a) => ABBREVIATIONS_MAP[a.toLowerCase()]);
  for (const [s, w] of SYMBOLS) text = text.replaceAll(s, w);
  return text.replace(/\s+/gu, " ").trim();
}

// --- stress (stress.py) --------------------------------------------------------------------------

const STRONG = new Set("aeo");
const WEAK = new Set("iu");
const UNSTRESSED = new Set(("il lo la i gli le un di a da in con su per tra fra del dal nel col sul al dei dai nei coi sui ai " +
  "dell dall nell sull all e ed o od ma se che non mi ti si ci vi ne").split(" "));
const ANTEPENULT = ("issimo issima issimi issime abile abili ibile ibili evole evoli ologo ologa ologi ologhe esimo esima esimi " +
  "esime agine agini aggine aggini igine igini ico ica iche avano evano ivano ebbero assero essero issero assimo essimo " +
  "arono erono irono").split(" ");
const STRESSED_IA = ("logia logie grafia grafie sofia sofie fonia fonie patia patie fobia fobie crazia crazie metria metrie " +
  "scopia scopie terapia terapie pedia pedie").split(" ");
const TIMBRE_ENDINGS = [
  ["mente", "é"], ["mento", "é"], ["menti", "é"], ["ezza", "é"], ["ezze", "é"], ["ese", "é"], ["esi", "é"],
  ["evole", "é"], ["evoli", "é"], ["ebbe", "é"], ["ebbero", "é"], ["eva", "é"], ["evi", "é"], ["evo", "é"],
  ["evano", "é"], ["essero", "é"], ["essimo", "é"], ["erono", "é"], ["ete", "é"], ["ere", "é"],
  ["estra", "è"], ["estre", "è"], ["estro", "è"], ["estri", "è"], ["erra", "è"], ["erre", "è"], ["edia", "è"],
  ["edie", "è"], ["edio", "è"], ["ezia", "è"], ["ezie", "è"], ["erico", "è"], ["erica", "è"], ["erici", "è"],
  ["eriche", "è"], ["edico", "è"], ["edica", "è"], ["edici", "è"], ["ediche", "è"], ["ente", "è"], ["enti", "è"],
  ["enza", "è"], ["enze", "è"], ["ento", "è"], ["enta", "è"], ["endo", "è"], ["ello", "è"], ["ella", "è"],
  ["elli", "è"], ["elle", "è"], ["ema", "è"], ["emi", "è"], ["esimo", "è"], ["esima", "è"], ["esimi", "è"],
  ["esime", "è"], ["ore", "ó"], ["ori", "ó"], ["oso", "ó"], ["osa", "ó"], ["osi", "ó"], ["ose", "ó"],
  ["one", "ó"], ["oni", "ó"], ["oce", "ó"], ["oci", "ó"], ["ondo", "ó"], ["onda", "ó"], ["ondi", "ó"],
  ["onde", "ó"], ["ogno", "ó"], ["ogni", "ó"], ["orno", "ó"], ["orni", "ó"], ["oggia", "ò"], ["oggio", "ò"],
  ["oggi", "ò"], ["ogge", "ò"], ["oco", "ò"], ["oca", "ò"], ["ochi", "ò"], ["oche", "ò"], ["orio", "ò"],
  ["oria", "ò"], ["orie", "ò"], ["ologo", "ò"], ["ologa", "ò"], ["ologi", "ò"], ["ologhe", "ò"],
];
const TIMBRE = Object.fromEntries(TIMBRE_ENDINGS); // later duplicates win, as in a Python dict
const SORTED_ENDINGS = Object.keys(TIMBRE).sort((a, b) => b.length - a.length); // stable, as Python's sorted
const NUMBER_PIECE_STRESS = {
  uno: "ùno", un: "ùn", due: "dùe", tre: "tré", quattro: "quàttro", cinque: "cìnque", sei: "sèi", sette: "sètte",
  otto: "òtto", nove: "nòve", dieci: "dièci", undici: "ùndici", dodici: "dódici", tredici: "trédici",
  quattordici: "quattòrdici", quindici: "quìndici", sedici: "sédici", diciassette: "diciassètte", diciotto: "diciòtto",
  diciannove: "diciannòve", venti: "vénti", trenta: "trénta", quaranta: "quarànta", cinquanta: "cinquànta",
  sessanta: "sessànta", settanta: "settànta", ottanta: "ottànta", novanta: "novànta", cento: "cènto", mille: "mìlle",
  mila: "mìla", milione: "milióne", milioni: "milióni", miliardo: "miliàrdo", miliardi: "miliàrdi",
};
const CLITICS = ["mi", "ti", "ci", "vi", "si", "lo", "la", "li", "le", "ne", "gli"];
const DOUBLED = ["me", "te", "ce", "ve", "se", "glie"].flatMap((a) => ["lo", "la", "li", "le", "ne"].map((b) => a + b));
const CHAINS = [...DOUBLED, ...CLITICS].sort((a, b) => b.length - a.length);
const MONOSYLLABIC = { da: "dà", di: "dì", fa: "fà", sta: "stà", va: "và" };
const SHORT_INFINITIVES = new Set(["fare", "dire", "dare", "stare"]);

function nuclei(word) {
  const base = stripAccents(word);
  const positions = [];
  for (let k = 0; k < base.length; k++) {
    const ch = base[k];
    if (!VOWELS.has(ch)) continue;
    const accented = Boolean(ACCENTED[word[k]]);
    const before = k > 0 ? base[k - 1] : "";
    const after = k + 1 < base.length ? base[k + 1] : "";
    if (!accented && WEAK.has(ch) && (VOWELS.has(after) || STRONG.has(before))) continue;
    positions.push(k);
  }
  return positions;
}

function timbre(word, k) {
  const vowel = word[k];
  const before = k > 0 ? word[k - 1] : "";
  if (vowel === "e" && before === "i") return "è";
  if (vowel === "o" && before === "u" && (k >= 2 ? word[k - 2] : "") !== "q") return "ò";
  for (const final of SORTED_ENDINGS) {
    const firstEo = [...final].findIndex((c) => c === "e" || c === "o");
    if (word.endsWith(final) && word.length - final.length + firstEo === k) return TIMBRE[final];
  }
  const after = k + 1 < word.length ? word[k + 1] : "";
  if (STRONG.has(before) || VOWELS.has(after)) return vowel === "e" ? "è" : "ò";
  if (vowel === "o" && k === word.length - 1 && nuclei(word).length === 1) return "ò";
  return WITH_ACCENT[vowel];
}

function placeAccent(word, k) {
  const letter = "eo".includes(word[k]) ? timbre(word, k) : WITH_ACCENT[word[k]];
  return word.slice(0, k) + letter + word.slice(k + 1);
}

function verbWithPronouns(word) {
  const divisions = CHAINS.filter((c) => word.endsWith(c) && word.length > c.length + 1).map((c) => [word.slice(0, -c.length), c]);
  for (const [verb, chain] of divisions) {
    const onlyNe = chain === "ne";
    if (MONOSYLLABIC[verb.slice(0, -1)] && verb[verb.length - 1] === chain[0]) {
      return MONOSYLLABIC[verb.slice(0, -1)] + verb[verb.length - 1] + chain;
    }
    const syllables = nuclei(verb).length;
    if (["ando", "endo", "ate", "ete", "ite"].some((e) => verb.endsWith(e)) && syllables >= 2 && (!onlyNe || syllables >= 3)) {
      return placeStress(verb) + chain;
    }
    if ((verb.endsWith("ar") || verb.endsWith("er") || verb.endsWith("ir")) && verb.length >= 3) {
      const inf = verb + "e";
      if (LEX.verbSet.has(inf) || Object.hasOwn(LEX.stress, inf) || SHORT_INFINITIVES.has(inf)) {
        return placeStress(inf).slice(0, -1) + chain;
      }
    }
  }
  for (const [verb, chain] of divisions) {
    if (LEX.imperatives[verb] && chain !== "ti" && chain !== "vi") return LEX.imperatives[verb] + chain;
  }
  return null;
}

// Present-tense third person plural: the stress of the singular (rilàssa → rilàssano), if the
// infinitive is in LEX.verbs (stress.present_plural)
const NOT_VERBS = new Set(["capitano", "perdono", "arcano", "popolano"]);
function presentPlural(word) {
  if (NOT_VERBS.has(word)) return null;
  let singular = null;
  if (word.endsWith("iscono") && LEX.verbSet.has(word.slice(0, -6) + "ire")) singular = word.slice(0, -4) + "e";
  else if (word.endsWith("ano") && LEX.verbSet.has(word.slice(0, -3) + "are")) singular = word.slice(0, -3) + "a";
  else if (word.endsWith("ono") && (LEX.verbSet.has(word.slice(0, -3) + "ere") || LEX.verbSet.has(word.slice(0, -3) + "ire"))) {
    singular = word.slice(0, -3) + "e";
  } else return null;
  const stressed = placeStress(singular);
  const k = [...stressed].findIndex((ch) => ACCENTED[ch]);
  if (k < 0 || k >= singular.length - 1) return null;
  return word.slice(0, k) + [...stressed][k] + word.slice(k + 1);
}

function fixWrittenAccent(word) {
  for (const [wrong, right] of [["chè", "ché"], ["trè", "tré"]]) {
    if (word.endsWith(wrong)) return word.slice(0, -wrong.length) + right;
  }
  return { "sè": "sé", "nè": "né" }[word] ?? word;
}

export function placeStress(word) {
  word = normalizeLetters(word);
  const positions = nuclei(word);
  const n = positions.length;
  if (hasAccent(word)) return fixWrittenAccent(word);
  if (Object.hasOwn(LEX.stress, word)) return LEX.stress[word];
  if (n === 0) return word;
  const pieces = numberPieces(word);
  if (pieces && NUMBER_PIECE_STRESS[pieces[pieces.length - 1]] && !(pieces.length === 1 && pieces[0] === "un")) {
    const last = pieces[pieces.length - 1];
    return word.slice(0, -last.length) + NUMBER_PIECE_STRESS[last];
  }
  const plural = n >= 3 && (word.endsWith("ano") || word.endsWith("ono")) ? presentPlural(word) : null;
  if (plural) return plural;
  const withPronouns = n >= 2 ? verbWithPronouns(word) : null;
  if (withPronouns) return withPronouns;
  const vowels = [...word].map((ch, k) => (VOWELS.has(ch) ? k : -1)).filter((k) => k >= 0);
  if (vowels.length === 2 && vowels[1] === vowels[0] + 1 && WEAK.has(word[vowels[0]]) && (vowels[0] > 0 ? word[vowels[0] - 1] : "") !== "q") {
    return placeAccent(word, vowels[0]);
  }
  if (n === 1 && UNSTRESSED.has(word)) return word;
  if (STRESSED_IA.some((e) => word.endsWith(e))) return placeAccent(word, word.length - 2);
  if (n >= 3 && ANTEPENULT.some((e) => word.endsWith(e))) return placeAccent(word, positions[n - 3]);
  if (n === 1) return placeAccent(word, positions[0]);
  return placeAccent(word, positions[n - 2]);
}

// --- reading: letters → phonemes (phonemes.py) -------------------------------------------------

const INTERVOCALIC_S = "z";
const VOICELESS_S_COMPOUNDS = [["sta", "sera"], ["gira", "sol"], ["para", "sol"], ["tocca", "sana"]];
const VOICED_Z = ["zer", "zon", "zanzar", "zain", "zel", "zebr", "zet", "zinc", "zenzer", "zucchero", "zaffir", "zigom", "zoo",
  "zodiac", "mezz", "azzurr", "romanz", "pranz", "brezz", "orz", "manz", "dozzin", "gazzett", "ozon", "bizantin"];
const VOICED_Z_PARTS = ["izzar", "izzat", "izzaz", "izzer", "izzand", "izzo", "izza", "izzi", "izze"];
const VOICELESS_Z_EXCEPTIONS = ["pizz", "stizz", "spizz", "schizz", "rizz", "guizz", "sprizz"];
const HARD_GLI = ["glic", "glif", "negligen", "anglican", "gangli"];
const IPA_VOWELS = new Set("ieɛaɔou");
const SOFTENING = new Set("ei");
const VOICED_CONSONANTS = new Set("bdglmnrv");
const ALWAYS_LONG = new Set(["ʃ", "ɲ", "ʎ", "ts", "dz"]);
export const PUNCTUATION = new Set([",", ";", ":", ".", "!", "?", "…"]);
const SIMPLE = Object.fromEntries([..."bdfjklmnprtvw"].map((c) => [c, c]));

function voicelessS(word) {
  const pieces = numberPieces(word);
  if (pieces && pieces.length > 1) {
    const out = new Set();
    let i = 0;
    for (const p of pieces) {
      if (i && p.startsWith("s")) out.add(i);
      i += p.length;
    }
    return out;
  }
  return new Set(VOICELESS_S_COMPOUNDS.filter(([a, b]) => word.startsWith(a + b)).map(([a]) => a.length));
}

function splitLetters(word) {
  const letters = [];
  for (const ch of word.normalize("NFC").toLowerCase()) {
    if (ACCENTED[ch]) letters.push({ written: ch, base: ACCENTED[ch][0], accented: true, timbre: ACCENTED[ch][1] });
    else if (ch === "y") letters.push({ written: ch, base: "i", accented: false });
    else if (ch >= "a" && ch <= "z") letters.push({ written: ch, base: ch, accented: false });
  }
  return letters;
}

// a phoneme: { s: symbol, stressed, long }
const show = (p) => (p.stressed ? "ˈ" : "") + p.s + (p.long ? "ː" : "");

function transcribeWord(word) {
  const letters = splitLetters(word);
  const plain = letters.map((l) => l.base).join("");
  const silentS = voicelessS(plain);
  const steps = [];
  let i = 0;
  let double = false;
  const base = (k = 0) => (i + k >= 0 && i + k < letters.length ? letters[i + k].base : "");
  const emit = (n, symbols, stressed = false) => {
    const phonemes = symbols.map((s) => ({ s, stressed, long: false }));
    if (double && phonemes.length) phonemes[0].long = true;
    steps.push(phonemes);
    double = false;
    i += n;
  };
  const silentI = () => {
    if (base() === "i" && !letters[i].accented && VOWELS.has(base(1))) emit(1, []);
  };
  while (i < letters.length) {
    if (VOWELS.has(base())) {
      const letter = letters[i];
      if (letter.accented) emit(1, [letter.timbre], true);
      else if ((letter.base === "i" || letter.base === "u") && VOWELS.has(base(1))) emit(1, [letter.base === "i" ? "j" : "w"]);
      else emit(1, [letter.base]);
      continue;
    }
    const c = base(), after = base(1), after2 = base(2);
    if (c === after || (c === "c" && after === "q")) {
      double = true;
      i += 1;
      continue;
    }
    if (c === "h") emit(1, []);
    else if (c === "c") {
      if (after === "h") emit(2, ["k"]);
      else if (SOFTENING.has(after)) { emit(1, ["tʃ"]); silentI(); }
      else emit(1, ["k"]);
    } else if (c === "g") {
      if (after === "h") emit(2, ["ɡ"]);
      else if (after === "l" && after2 === "i" && !HARD_GLI.some((p) => plain.includes(p))) { emit(2, ["ʎ"]); silentI(); }
      else if (after === "n") { emit(2, ["ɲ"]); silentI(); }
      else if (SOFTENING.has(after)) { emit(1, ["dʒ"]); silentI(); }
      else emit(1, ["ɡ"]);
    } else if (c === "s") {
      if (after === "c" && SOFTENING.has(after2)) { emit(2, ["ʃ"]); silentI(); }
      else if (VOICED_CONSONANTS.has(after)) emit(1, ["z"]);
      else if (silentS.has(i)) emit(1, ["s"]);
      else if (VOWELS.has(base(-1)) && VOWELS.has(after)) emit(1, [INTERVOCALIC_S]);
      else emit(1, ["s"]);
    } else if (c === "z") {
      if (VOICED_Z.some((p) => plain.startsWith(p))) emit(1, ["dz"]);
      else if (VOICED_Z_PARTS.some((p) => plain.includes(p)) && !VOICELESS_Z_EXCEPTIONS.some((p) => plain.includes(p))) emit(1, ["dz"]);
      else emit(1, ["ts"]);
    } else if (c === "q") emit(1, ["k"]);
    else if (c === "x") emit(1, ["k", "s"]);
    else emit(1, [SIMPLE[c]]);
  }
  // ʃ ɲ ʎ ts dz after a vowel are always long
  let previous = "";
  for (const phonemes of steps) {
    if (!phonemes.length) continue;
    const first = phonemes[0];
    if (ALWAYS_LONG.has(first.s) && !first.long && IPA_VOWELS.has(previous)) first.long = true;
    previous = phonemes[phonemes.length - 1].s;
  }
  return steps.flat();
}

export function splitSentence(text) {
  text = text.normalize("NFC").toLowerCase().replaceAll("’", "'").replaceAll("...", "…");
  const pieces = text.match(/[a-zàáèéìíòóùú']+|[,;:.!?…]/gu) || [];
  return pieces.map((p) => p.replace(/^'+|'+$/g, "")).filter((p) => p);
}

function stressPiece(piece) {
  const parts = piece.split("'").filter((p) => p);
  return parts.length ? parts.slice(0, -1).join("") + placeStress(parts[parts.length - 1]) : "";
}

// The phonemes the model reads: "|" at the start, between words, and at the end if there is no punctuation.
export function modelPhonemes(text) {
  const out = [];
  for (const piece of splitSentence(normalizeText(text))) {
    if (PUNCTUATION.has(piece)) {
      out.push(piece);
      continue;
    }
    if (out.length && !PUNCTUATION.has(out[out.length - 1])) out.push("|");
    out.push(...transcribeWord(stressPiece(piece)).map(show));
  }
  return ["|", ...out, ...(out.length && PUNCTUATION.has(out[out.length - 1]) ? [] : ["|"])];
}
