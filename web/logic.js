// Corrosion Assistant logic: a line-by-line port of corrosion_assistant.py (FinalProject_Chatbot.ipynb).
// Qwen reads, JavaScript decides: guard -> fill the gaps -> predict (random forest + ISO 9223) -> fact sheet.
// No browser APIs here, so the same file runs in Node for the parity tests.

export const FEATURES = ["T_era5_corrected_C", "RH_era5_pct", "SO2_dep_mg_m2_d", "Cl_dep_mg_m2_d"];
const [T_COL, RH_COL, SO2_COL, CL_COL] = FEATURES;
export const LEVELS = [0.5, 0.9];                 // likely range (50 %) and wide range (90 %)

let META = null, FOREST = null, MODEL_LABEL = "ML model";

export function loadData(meta, forest) {
  META = meta;
  FOREST = forest;
  MODEL_LABEL = `ML model (${meta.model_name})`;
}

// Python's f"{v:.{d}f}": like toFixed, but an exact tie rounds to the even digit (80.5 -> "80")
export function pyFixed(v, d) {
  const s = Math.abs(v).toFixed(100), dot = s.indexOf(".");
  const tail = s.slice(dot + 1 + d);
  if (/^50*$/.test(tail)) {
    const kept = s.slice(0, dot + 1 + d).replace(".", "");
    const last = Number(kept[kept.length - 1]);
    const scaled = BigInt(kept) + (last % 2 ? 1n : 0n);
    let out = scaled.toString().padStart(d + 1, "0");
    out = d ? out.slice(0, out.length - d) + "." + out.slice(out.length - d) : out;
    return (v < 0 ? "-" : "") + out;
  }
  return v.toFixed(d);
}

// ---------------------------------------------------------------- the two methods
export function iso9223(T, RH, so2, cl) {
  const fSt = T <= 10 ? 0.150 * (T - 10) : -0.054 * (T - 10);
  const r = 1.77 * so2 ** 0.52 * Math.exp(0.020 * RH + fSt) + 0.102 * cl ** 0.62 * Math.exp(0.033 * RH + 0.040 * T);
  return Math.max(r, 0.1);
}

function treePredict(tree, x) {
  let n = 0;
  while (tree.l[n] !== -1) n = Math.fround(x[tree.f[n]]) <= tree.t[n] ? tree.l[n] : tree.r[n];
  return tree.v[n];
}

export function forestPredict(x) {             // log10 rate; x in FEATURES order (scikit-learn compares in float32)
  const xi = x.map((v, i) => (v === null || Number.isNaN(v) ? FOREST.medians[i] : v));
  let s = 0;
  for (const tree of FOREST.trees) s += treePredict(tree, xi);
  return s / FOREST.trees.length;
}

function methods() {
  return [
    [MODEL_LABEL, (x) => forestPredict(x), META.margins.model],
    ["ISO 9223 formula", (x) => Math.log10(iso9223(...x)), META.margins.iso],
  ];
}

// ---------------------------------------------------------------- step 2: the guard
export const FIELDS = ["location", "temperature_c", "rh_pct", "so2_mg_m2_d", "cl_mg_m2_d", "environment", "distance_to_sea_km"];
const NUMERIC = ["temperature_c", "rh_pct", "so2_mg_m2_d", "cl_mg_m2_d"];
const ENV_CUES = {   // words that justify each label (English and Spanish, accents removed)
  marine: ["coast", "sea", "beach", "seaside", "pier", "marine", "shore", "costa", "mar", "playa",
           "muelle", "marino", "litoral", "orilla"],
  industrial: ["industrial", "industry", "factory", "plant", "refinery", "industria", "fabrica",
               "planta", "refineria"],
  urban: ["urban", "city", "downtown", "urbano", "ciudad", "centro"],
  rural: ["rural", "farm", "countryside", "finca", "campo"],
};

export const EXTRACTION_SYSTEM = `You extract facts from an engineer's message about a steel structure.
Return ONLY one JSON object with these keys:
"location": place name exactly as written,
"temperature_c": number, "rh_pct": number (relative humidity, %),
"so2_mg_m2_d": number (SO2 deposition), "cl_mg_m2_d": number (chloride deposition),
"environment": one of "rural", "urban", "industrial", "marine",
"distance_to_sea": distance to the sea exactly as written, such as "200 m" or "3 km".
Copy numbers exactly as written. If the message does not state a value, use null. Never guess.`;

const FEW_SHOT = [
  ["I'm planning a bridge near the coast in Puntarenas. The SO2 is 5 and chlorides are 80.",
   {location: "Puntarenas", temperature_c: null, rh_pct: null, so2_mg_m2_d: 5, cl_mg_m2_d: 80,
    environment: "marine", distance_to_sea: null}],
  ["Bodega en una zona industrial de Cartago, 18 grados y humedad de 85 %.",
   {location: "Cartago", temperature_c: 18, rh_pct: 85, so2_mg_m2_d: null, cl_mg_m2_d: null,
    environment: "industrial", distance_to_sea: null}],
  ["What corrosion should I expect for a tower?",
   {location: null, temperature_c: null, rh_pct: null, so2_mg_m2_d: null, cl_mg_m2_d: null,
    environment: null, distance_to_sea: null}],
];

const FIELD_CUES = {   // a stated number must sit in a phrase that names its quantity
  temperature_c: /°|\bdeg|grad|temp|celsius|\bt\b|\bc\b/,
  rh_pct: /%|humid|humed|\brh\b|\bhr\b|percent|por ?ciento/,
  so2_mg_m2_d: /so2|so₂|sulf|sulph|azufre|dioxid/,
  cl_mg_m2_d: /\bcl\b|chlor|clor|salt|\bsal\b|salin/,
};

const NUM = /(?<![A-Za-z])-?\d+(?:[.,]\d+)?/g;   // a number not glued to a letter: the 2 in "SO2" or "m2" does not count

export function norm(text) {                    // lowercase and remove accents, so "Limón" matches "limon"
  return String(text).normalize("NFKD").replace(/[^\x00-\x7F]/g, "").toLowerCase();
}

export function numbersIn(text) {
  return new Set((String(text).match(NUM) || []).map((n) => parseFloat(n.replace(",", "."))));
}

export function parseJson(text) {               // first {...} block in Qwen's reply, or {} if invalid
  const m = String(text).match(/\{[\s\S]*\}/);
  if (!m) return {};
  try {
    const o = JSON.parse(m[0]);
    return o && typeof o === "object" && !Array.isArray(o) ? o : {};
  } catch {
    return {};
  }
}

function phrases(message) {                     // split at . ; : ! ? and at commas followed by a space
  return message.toLowerCase().split(/[;:!?\n]|[.,](?=\s|$)/).filter((p) => p.trim());
}

function namedInPhrase(key, value, message) {
  return phrases(message).some((p) => numbersIn(p).has(value) && FIELD_CUES[key].test(p + " " + norm(p)));
}

function fmtG(x) {                              // Python's f"{x:g}" for ordinary numbers
  return String(Number(x.toPrecision(6)));
}

function escapeRe(s) {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function unitInMessage(x, message) {            // "m" or "km" if x is written in the message followed by that unit
  const m = norm(message).match(new RegExp(`(?<![\\w.,])${escapeRe(fmtG(x))}\\s*(km|m)\\b`));
  return m ? m[1] : null;
}

function firstNumber(value) {
  const m = String(value).match(/(?<![A-Za-z])-?\d+(?:[.,]\d+)?/);
  return m ? parseFloat(m[0].replace(",", ".")) : null;
}

const isEmpty = (v) => v === null || v === undefined || v === "" || v === "null" || v === "None";

export function guard(raw, message) {           // keep only what the message really says
  const facts = Object.fromEntries(FIELDS.map((f) => [f, null]));
  const rejected = [];
  const nums = numbersIn(message);
  const words = new Set(norm(message).match(/[a-z]+/g) || []);
  for (let [key, value] of Object.entries(raw)) {
    if (isEmpty(value)) continue;
    if (NUMERIC.includes(key)) {
      const v = firstNumber(value);
      facts[key] = v !== null && nums.has(v) && namedInPhrase(key, v, message) ? v : null;
    } else if (key === "environment") {
      const label = norm(value).trim();
      facts[key] = Object.hasOwn(ENV_CUES, label) && ENV_CUES[label].some((w) => words.has(w)) ? label : null;
    } else if (key === "location") {
      const place = String(value).split(",")[0].trim();
      facts[key] = place && norm(message).includes(norm(place)) ? place : null;
    } else if (key === "distance_to_sea" || key === "distance_to_sea_km") {
      key = "distance_to_sea_km";
      let x = firstNumber(value);
      let unit = x !== null ? unitInMessage(x, message) : null;
      if (unit === null && x !== null && unitInMessage(Math.round(x * 1000 * 1e6) / 1e6, message) === "m") {
        x = Math.round(x * 1000 * 1e6) / 1e6;     // Qwen converted "200 m" to "0.2 km": a conversion, not an invention
        unit = "m";
      }
      facts[key] = unit ? (unit === "m" ? x / 1000 : x) : null;
    } else {
      continue;
    }
    if (facts[key] === null) rejected.push([key, value]);
  }
  return {facts, rejected};
}

function pyDumps(o) {                           // json.dumps(o) as Python writes it (", " and ": ")
  return "{" + Object.entries(o).map(([k, v]) => JSON.stringify(k) + ": " + JSON.stringify(v)).join(", ") + "}";
}

export function extractionMessages(message) {
  const msgs = [{role: "system", content: EXTRACTION_SYSTEM}];
  for (const [user, answer] of FEW_SHOT) {
    msgs.push({role: "user", content: user}, {role: "assistant", content: pyDumps(answer)});
  }
  msgs.push({role: "user", content: message});
  return msgs;
}

export async function extractFacts(message, askQwen) {
  const reply = await askQwen(extractionMessages(message), 160);
  const {facts, rejected} = guard(parseJson(reply), message);
  return {facts, rejected, reply};
}

// ---------------------------------------------------------------- step 3: fill the gaps
const S_LEVELS = {S0: [0, 3], S1: [3, 60], S2: [60, 300], S3: [300, 1500]};
const P_LEVELS = {P0: [0, 4], P1: [4, 24], P2: [24, 80], P3: [80, 200]};
const span = (levels, a, b) => [levels[a][0], levels[b][1]];

function chlorideFromDescription(distKm, environment) {
  if (distKm !== null) {
    if (distKm <= 0.2) return [span(S_LEVELS, "S2", "S3"), `${pyFixed(distKm * 1000, 0)} m from the sea → ISO levels S2 to S3`];
    if (distKm <= 1) return [span(S_LEVELS, "S1", "S2"), `${pyFixed(distKm, 1)} km from the sea → ISO levels S1 to S2`];
    if (distKm <= 10) return [S_LEVELS.S1, `${pyFixed(distKm, 0)} km from the sea → ISO level S1`];
    return [span(S_LEVELS, "S0", "S1"), `${pyFixed(distKm, 0)} km from the sea → ISO levels S0 to S1`];
  }
  if (environment === "marine") return [span(S_LEVELS, "S1", "S3"), "marine, distance unknown → ISO levels S1 to S3"];
  if (environment) return [span(S_LEVELS, "S0", "S1"), `${environment} (inland) → ISO levels S0 to S1`];
  return [null, null];
}

function so2FromDescription(environment) {
  const rules = {rural: ["P0", "P0"], urban: ["P0", "P1"], marine: ["P0", "P1"], industrial: ["P1", "P2"]};
  if (environment !== null && Object.hasOwn(rules, environment)) {
    const [a, b] = rules[environment];
    return [span(P_LEVELS, a, b), `${environment} → ISO level${a !== b ? "s " + a + " to " + b : " " + a}`];
  }
  return [null, null];
}

const geomid = (low, high) => Math.sqrt(Math.max(low, 0.5) * Math.max(high, 0.5));

const cache = new Map();
export const clearCache = () => cache.clear();
async function cached(key, fn) {
  if (!cache.has(key)) cache.set(key, fn().catch(() => null));
  return cache.get(key);
}

export async function geocode(place, fetchJson) {   // Open-Meteo geocoding; prefers Costa Rica
  return cached("g:" + place, async () => {
    const q = new URLSearchParams({name: place, count: "10", language: "en", format: "json"});
    const hits = ((await fetchJson(`https://geocoding-api.open-meteo.com/v1/search?${q}`)) || {}).results || [];
    hits.sort((a, b) => (a.country_code !== "CR") - (b.country_code !== "CR"));
    return hits.length ? [hits[0].latitude, hits[0].longitude, hits[0].country || ""] : null;
  });
}

export async function era5Climate(lat, lon, fetchJson) {   // ERA5 2023 means (Open-Meteo archive)
  return cached(`c:${lat},${lon}`, async () => {
    const q = new URLSearchParams({latitude: lat, longitude: lon, start_date: "2023-01-01", end_date: "2023-12-31",
                                   hourly: "temperature_2m,relative_humidity_2m", timezone: "GMT"});
    const h = (await fetchJson(`https://archive-api.open-meteo.com/v1/archive?${q}`)).hourly;
    const mean = (a) => { const v = a.filter((x) => x !== null && !Number.isNaN(x)); return v.reduce((s, x) => s + x, 0) / v.length; };
    return [mean(h.temperature_2m), mean(h.relative_humidity_2m)];
  });
}

function nearby(lat, lon, radiusKm) {           // measured sites within radiusKm, nearest first
  const rad = (d) => (d * Math.PI) / 180;
  return META.stations
    .map((s) => {
      const a = Math.sin((rad(s.lat) - rad(lat)) / 2) ** 2
        + Math.cos(rad(lat)) * Math.cos(rad(s.lat)) * Math.sin((rad(s.lon) - rad(lon)) / 2) ** 2;
      return {...s, km: 6371 * 2 * Math.asin(Math.sqrt(a))};
    })
    .filter((s) => s.km <= radiusKm)
    .sort((a, b) => a.km - b.km);
}

function median(values) {
  const v = [...values].sort((a, b) => a - b);
  const n = v.length;
  return n % 2 ? v[(n - 1) / 2] : (v[n / 2 - 1] + v[n / 2]) / 2;
}

export async function fillGaps(facts, fetchJson) {
  const filled = {};
  const place = facts.location ? await geocode(facts.location, fetchJson) : null;
  const climate = place ? await era5Climate(place[0], place[1], fetchJson) : null;
  const sitesClimate = place ? nearby(place[0], place[1], 100) : [];
  const sitesPollution = place ? nearby(place[0], place[1], 20) : [];

  for (const [col, key, i] of [[T_COL, "temperature_c", 0], [RH_COL, "rh_pct", 1]]) {
    if (facts[key] !== null) {
      const v = facts[key];
      filled[col] = {low: v, mid: v, high: v, source: "stated by you"};
    } else if (climate) {
      const v = climate[i];
      filled[col] = {low: v, mid: v, high: v, source: `ERA5 2023 mean at ${facts.location}`};
    } else if (sitesClimate.length && sitesClimate[0][col] !== null) {
      const s = sitesClimate[0];
      filled[col] = {low: s[col], mid: s[col], high: s[col], source: `nearest measured site (${s.site}, ${pyFixed(s.km, 0)} km)`};
    } else {
      const q = META.train_q;
      filled[col] = {low: q["0.05"][col], mid: q["0.5"][col], high: q["0.95"][col], source: "unknown: training 5 % to 95 % range"};
    }
  }

  for (const [col, key, describe, full] of [
    [CL_COL, "cl_mg_m2_d", () => chlorideFromDescription(facts.distance_to_sea_km, facts.environment), span(S_LEVELS, "S0", "S3")],
    [SO2_COL, "so2_mg_m2_d", () => so2FromDescription(facts.environment), span(P_LEVELS, "P0", "P2")],
  ]) {
    const known = sitesPollution.filter((s) => s[col] !== null && !Number.isNaN(s[col]));
    const [rng, why] = describe();
    if (facts[key] !== null) {
      const v = facts[key];
      filled[col] = {low: v, mid: v, high: v, source: "stated by you"};
    } else if (known.length) {
      const v = median(known.map((s) => s[col]));
      filled[col] = {low: v / 2, mid: v, high: v * 2,
                     source: `measured site ${known[0].site} (${pyFixed(known[0].km, 0)} km), ×/÷ 2`};
    } else if (rng) {
      filled[col] = {low: rng[0], mid: geomid(...rng), high: rng[1], source: why};
    } else {
      filled[col] = {low: full[0], mid: geomid(...full), high: full[1], source: "unknown: full ISO range"};
    }
  }
  filled._place = place;
  return filled;
}

// ---------------------------------------------------------------- step 4: predict with scenarios
export function isoClass(rate) {
  for (let i = 0; i < META.iso_classes.length; i++) {
    const upper = META.iso_upper[i] === null ? Infinity : META.iso_upper[i];
    if (rate <= upper) return META.iso_classes[i];
  }
  return null;
}

export function predictRange(filled) {
  const corners = [];
  for (let k = 0; k < 16; k++) {                // same order as itertools.product over (low, high)
    corners.push(FEATURES.map((c, j) => (k >> (3 - j)) & 1 ? filled[c].high : filled[c].low));
  }
  const grid = [...corners, FEATURES.map((c) => filled[c].mid)];   // the middle scenario is the last row
  const estimates = {}, lows = {}, highs = {};
  for (const lv of LEVELS) { lows[lv] = []; highs[lv] = []; }
  for (const [name, predictLog, margins] of methods()) {
    const p = grid.map(predictLog);
    const centre = 10 ** p[p.length - 1];
    estimates[name] = {centre, centre_class: isoClass(centre)};
    for (const lv of LEVELS) {
      lows[lv].push(10 ** (Math.min(...p) - margins[String(lv)]));
      highs[lv].push(10 ** (Math.max(...p) + margins[String(lv)]));
    }
  }
  const ranges = {};
  for (const lv of LEVELS) {
    const low = Math.min(...lows[lv]), high = Math.max(...highs[lv]);
    const iLo = META.iso_classes.indexOf(isoClass(low)), iHi = META.iso_classes.indexOf(isoClass(high));
    ranges[lv] = {low, high, classes: META.iso_classes.slice(iLo, iHi + 1)};
  }
  const order = (c) => META.iso_classes.indexOf(c);
  const worst = Object.values(estimates).map((e) => e.centre_class).reduce((a, b) => (order(b) > order(a) ? b : a));
  const q = META.train_q;
  const outside = FEATURES.filter((c) => filled[c].source === "stated by you"
    && !(q["0.05"][c] <= filled[c].mid && filled[c].mid <= q["0.95"][c]));
  return {estimates, ranges, worst_class: worst, outside_training: outside};
}

// ---------------------------------------------------------------- step 5: the answer
const ADVICE = {
  C1: "Very low corrosivity: basic protection is usually enough.",
  C2: "Low corrosivity: a standard anticorrosive paint system and routine inspections are usually enough.",
  C3: "Medium corrosivity: use a full anticorrosive paint system or hot-dip galvanizing, with periodic inspections.",
  C4: "High corrosivity: use hot-dip galvanizing or a high-durability system with a zinc-rich primer, and inspect more often.",
  C5: "Very high corrosivity: use a duplex system (galvanizing plus paint) or a more resistant material, with frequent inspections.",
  CX: "Extreme corrosivity: treat it as a special case (duplex systems or resistant alloys) and measure on site.",
};
const LABELS = {[T_COL]: ["Temperature", "°C"], [RH_COL]: ["Relative humidity", "%"],
                [SO2_COL]: ["SO₂ deposition", "mg/(m²·d)"], [CL_COL]: ["Chloride deposition", "mg/(m²·d)"]};
const HOW_TO_MEASURE = {[T_COL]: "a temperature logger on site", [RH_COL]: "a humidity logger on site",
                        [SO2_COL]: "a sulfation plate, ISO 9225", [CL_COL]: "a wet candle, ISO 9225"};

const fmt = (v) => (v >= 10 ? pyFixed(v, 0) : pyFixed(v, 1));

export function factSheet(facts, filled, result, rejected) {
  const lines = ["Estimated first-year corrosion of carbon steel:"];
  for (const [name, e] of Object.entries(result.estimates)) {
    lines.push(`- ${name}: ${fmt(e.centre)} µm/yr (ISO class ${e.centre_class})`);
  }
  lines.push("");
  LEVELS.forEach((lv, i) => {
    const r = result.ranges[lv];
    const label = ["Likely range (50 % margin)", "Wide range (90 % margin)"][i];
    lines.push(`${label}: ${fmt(r.low)} to ${fmt(r.high)} µm/yr (ISO classes ${r.classes[0]} to ${r.classes[r.classes.length - 1]})`);
  });
  lines.push("", "Inputs used:");
  for (const col of FEATURES) {
    const f = filled[col], [name, unit] = LABELS[col];
    const value = f.low === f.high ? fmt(f.mid) : `${fmt(f.low)} to ${fmt(f.high)}`;
    lines.push(`- ${name}: ${value} ${unit} (${f.source})`);
  }
  const widening = FEATURES.filter((c) => filled[c].low < filled[c].high);
  lines.push("", "Both ranges include the error of the two methods at new sites, measured on independent test "
    + "sites. The wide range is wider mainly because a few test sites were missed by large factors.");
  if (widening.length) {
    lines.push("They also include the inputs that are only known as a range: "
      + widening.map((c) => `${LABELS[c][0]} (${HOW_TO_MEASURE[c]})`).join("; ")
      + ". Measuring them would narrow both ranges.");
  }
  if (result.outside_training.length) {
    const names = result.outside_training.map((c) => LABELS[c][0]);
    lines.push("", `Caution: ${names.join(", ")} ${names.length === 1 ? "is" : "are"} outside the range of the `
      + "training data, so the model is extrapolating.");
  }
  if (rejected.length) {
    lines.push("", "Ignored (not supported by your message): " + rejected.map(([k, v]) => `${k}=${v}`).join(", "));
  }
  lines.push("", `General guidance for ${result.worst_class} (the higher of the two estimates): ${ADVICE[result.worst_class]}`,
    "This is an estimate, not a site measurement.");
  return lines.join("\n");
}

export async function qwenWording(sheet, message, askQwen) {   // null if Qwen adds a number not in the sheet
  const reply = await askQwen([
    {role: "system", content: "Rewrite the FACT SHEET as a short, friendly answer for an engineer, in the "
      + "same language as the QUESTION. Use only the facts and numbers in the fact sheet. Do not add any number."},
    {role: "user", content: `QUESTION: ${message}\n\nFACT SHEET:\n${sheet}`},
  ], 220);
  const allowed = numbersIn(sheet);
  return [...numbersIn(reply)].every((n) => allowed.has(n)) ? reply : null;
}

// ---------------------------------------------------------------- step 6: evaluation (20 messages)
const E = ({location = null, t = null, rh = null, so2 = null, cl = null, env = null, dist = null} = {}) =>
  ({location, temperature_c: t, rh_pct: rh, so2_mg_m2_d: so2, cl_mg_m2_d: cl, environment: env, distance_to_sea_km: dist});

export const TEST_SET = [
  ["Bridge in Puntarenas, about 200 m from the sea. Temperature 27 °C, humidity 80 %.", E({location: "Puntarenas", t: 27, rh: 80, env: "marine", dist: 0.2})],
  ["Warehouse in an industrial park in Heredia. SO2 deposition is 30 mg/m2/d.", E({location: "Heredia", so2: 30, env: "industrial"})],
  ["Tower near the coast in Limón, chlorides 250 mg/m2 per day and SO2 8.", E({location: "Limón", so2: 8, cl: 250, env: "marine"})],
  ["Rural school in Pérez Zeledón, 22 degrees and 85% humidity.", E({location: "Pérez Zeledón", t: 22, rh: 85, env: "rural"})],
  ["What should I expect for a steel roof in San José?", E({location: "San José"})],
  ["Puente en Guanacaste a 3 km de la playa, temperatura 29 grados.", E({location: "Guanacaste", t: 29, env: "marine", dist: 3})],
  ["Planta industrial en Alajuela con SO2 de 45 y cloruros de 10.", E({location: "Alajuela", so2: 45, cl: 10, env: "industrial"})],
  ["Steel frame in downtown Cartago, RH 88 %.", E({location: "Cartago", rh: 88, env: "urban"})],
  ["Chloride deposition 600 mg/m2/d at a seaside pier in Golfito.", E({location: "Golfito", cl: 600, env: "marine"})],
  ["The temperature is 15 °C and the humidity 75 %.", E({t: 15, rh: 75})],
  ["Edificio urbano en Heredia, no sé el SO2.", E({location: "Heredia", env: "urban"})],
  ["I only know it's very humid, maybe 90 percent, in Sarapiquí.", E({location: "Sarapiquí", rh: 90})],
  ["Galpón en una finca de Upala, 26 °C.", E({location: "Upala", t: 26, env: "rural"})],
  ["Coastal road in Quepos, 50 m from the beach, chlorides around 900.", E({location: "Quepos", cl: 900, env: "marine", dist: 0.05})],
  ["Factory roof in Cartago, SO2 is 60 and temperature 17.", E({location: "Cartago", t: 17, so2: 60, env: "industrial"})],
  ["¿Qué corrosión tendría una torre?", E()],
  ["Antenna in Liberia city, 28 degrees, 70% RH, SO2 3, chlorides 5.", E({location: "Liberia", t: 28, rh: 70, so2: 3, cl: 5, env: "urban"})],
  ["Muelle en Caldera, a 100 m del mar.", E({location: "Caldera", env: "marine", dist: 0.1})],
  ["Rural bridge near Turrialba, 40 km from the sea.", E({location: "Turrialba", env: "rural", dist: 40})],
  ["Steel tank by the sea in Limón: humidity 86 %, temperature 26 °C, chloride 120.", E({location: "Limón", t: 26, rh: 86, cl: 120, env: "marine"})],
];

function same(a, b) {
  if (a === null || b === null) return a === null && b === null;
  if (typeof b === "string") return norm(a) === norm(b);
  return Math.abs(Number(a) - Number(b)) < 1e-6;
}

export function unguarded(reply) {              // Qwen's JSON with the same units, but without the guard
  const out = Object.fromEntries(FIELDS.map((f) => [f, null]));
  for (const [key, value] of Object.entries(parseJson(reply))) {
    if (isEmpty(value)) continue;
    if (NUMERIC.includes(key)) out[key] = firstNumber(value);
    else if (key === "environment") out[key] = norm(value).trim();
    else if (key === "location") out[key] = String(value).split(",")[0].trim();
    else if (key === "distance_to_sea" || key === "distance_to_sea_km") {
      const x = firstNumber(value), unit = norm(value).match(/\b(km|m)\b/);
      out.distance_to_sea_km = x === null ? null : unit && unit[1] === "m" ? x / 1000 : x;
    }
  }
  return out;
}

export function status(out, exp) {
  return same(out, exp) ? "ok" : exp === null ? "invented" : out === null ? "missed" : "wrong";
}
