"""Corrosion Assistant: Qwen3-0.6B reads the message, Python decides.

The same code as the notebook FinalProject_Chatbot.ipynb, packaged as a module for the app:
extract (Qwen) -> guard -> fill the gaps -> predict (ML model and ISO 9223 formula) -> fact sheet.
Call load_artifact() and load_qwen() once, then chat(message).
"""
import json
import re
import unicodedata
from functools import lru_cache
from itertools import product

import joblib
import numpy as np
import pandas as pd
import requests

# The four inputs of the ISO 9223 dose-response function, as named in the training data
FEATURES = ["T_era5_corrected_C", "RH_era5_pct", "SO2_dep_mg_m2_d", "Cl_dep_mg_m2_d"]
T_COL, RH_COL, SO2_COL, CL_COL = FEATURES
LEVELS = (0.5, 0.9)                        # likely range (50 %) and wide range (90 %)

ARTIFACT = CORROSION_MODEL = MARGINS = ISO_CLASSES = ISO_UPPER = TRAIN_Q = STATIONS = METHODS = None
tokenizer = qwen = torch = None


def iso9223_carbon_steel(T, RH, so2, cl):
    """ISO 9223:2012 dose-response function for carbon steel: first-year loss in µm/yr (same code as the ML notebook)."""
    T, RH = np.asarray(T, float), np.asarray(RH, float)
    so2, cl = np.asarray(so2, float), np.asarray(cl, float)
    f_st = np.where(T <= 10, 0.150 * (T - 10), -0.054 * (T - 10))
    r = 1.77 * so2 ** 0.52 * np.exp(0.020 * RH + f_st) + 0.102 * cl ** 0.62 * np.exp(0.033 * RH + 0.040 * T)
    return np.clip(r, 0.1, None)


def load_artifact(path):
    """Load the file exported by FinalProject_ML.ipynb: model, margins at new sites, training ranges, measured sites."""
    global ARTIFACT, CORROSION_MODEL, MARGINS, ISO_CLASSES, ISO_UPPER, TRAIN_Q, STATIONS, METHODS
    ARTIFACT = joblib.load(path)
    assert list(ARTIFACT["features"]) == FEATURES, ARTIFACT["features"]
    CORROSION_MODEL = ARTIFACT["model"]
    MARGINS = ARTIFACT["margins_log10"]        # {"model" or "iso": {coverage level: half-width in log10}}
    ISO_CLASSES, ISO_UPPER = ARTIFACT["iso_classes"], ARTIFACT["iso_upper"]
    TRAIN_Q = ARTIFACT["train_quantiles"]      # 5 %, 50 %, 95 % of each input in the training data
    STATIONS = (ARTIFACT["stations"].dropna(subset=["lat", "lon"])
                .groupby(["site", "country", "lat", "lon"], as_index=False)[FEATURES].median())
    # name: (function that maps a table of the four inputs to log10 rates, margins at new sites by level)
    METHODS = {
        f"ML model ({ARTIFACT['model_name']})": (lambda g: CORROSION_MODEL.predict(g), MARGINS["model"]),
        "ISO 9223 formula": (lambda g: np.log10(iso9223_carbon_steel(*(g[c] for c in FEATURES))), MARGINS["iso"]),
    }
    return ARTIFACT


def load_qwen(source="Qwen/Qwen3-0.6B", threads=2):
    """Load Qwen3-0.6B on CPU (a Hugging Face model id or a local folder)."""
    global tokenizer, qwen, torch
    import torch as _torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch = _torch
    torch.set_num_threads(threads)
    tokenizer = AutoTokenizer.from_pretrained(source)
    qwen = AutoModelForCausalLM.from_pretrained(source, dtype=torch.float32)
    qwen.eval()


def ask_qwen(messages, max_new_tokens=160):
    """One deterministic reply from Qwen3-0.6B, with thinking mode off."""
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        out = qwen.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                            temperature=None, top_p=None, top_k=None)   # greedy: no sampling settings
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


FIELDS = ["location", "temperature_c", "rh_pct", "so2_mg_m2_d", "cl_mg_m2_d", "environment", "distance_to_sea_km"]
NUMERIC = ["temperature_c", "rh_pct", "so2_mg_m2_d", "cl_mg_m2_d"]
ENV_CUES = {   # words that justify each label (English and Spanish, accents removed)
    "marine": ["coast", "sea", "beach", "seaside", "pier", "marine", "shore", "costa", "mar", "playa",
               "muelle", "marino", "litoral", "orilla"],
    "industrial": ["industrial", "industry", "factory", "plant", "refinery", "industria", "fabrica",
                   "planta", "refineria"],
    "urban": ["urban", "city", "downtown", "urbano", "ciudad", "centro"],
    "rural": ["rural", "farm", "countryside", "finca", "campo"],
}

EXTRACTION_SYSTEM = """You extract facts from an engineer's message about a steel structure.
Return ONLY one JSON object with these keys:
"location": place name exactly as written,
"temperature_c": number, "rh_pct": number (relative humidity, %),
"so2_mg_m2_d": number (SO2 deposition), "cl_mg_m2_d": number (chloride deposition),
"environment": one of "rural", "urban", "industrial", "marine",
"distance_to_sea": distance to the sea exactly as written, such as "200 m" or "3 km".
Copy numbers exactly as written. If the message does not state a value, use null. Never guess."""

FEW_SHOT = [
    ("I'm planning a bridge near the coast in Puntarenas. The SO2 is 5 and chlorides are 80.",
     {"location": "Puntarenas", "temperature_c": None, "rh_pct": None, "so2_mg_m2_d": 5, "cl_mg_m2_d": 80,
      "environment": "marine", "distance_to_sea": None}),
    ("Bodega en una zona industrial de Cartago, 18 grados y humedad de 85 %.",
     {"location": "Cartago", "temperature_c": 18, "rh_pct": 85, "so2_mg_m2_d": None, "cl_mg_m2_d": None,
      "environment": "industrial", "distance_to_sea": None}),
    ("What corrosion should I expect for a tower?",
     {"location": None, "temperature_c": None, "rh_pct": None, "so2_mg_m2_d": None, "cl_mg_m2_d": None,
      "environment": None, "distance_to_sea": None}),
]

FIELD_CUES = {   # a stated number must sit in a phrase that names its quantity (regular expressions)
    "temperature_c": r"°|\bdeg|grad|temp|celsius|\bt\b|\bc\b",
    "rh_pct": r"%|humid|humed|\brh\b|\bhr\b|percent|por ?ciento",
    "so2_mg_m2_d": r"so2|so₂|sulf|sulph|azufre|dioxid",
    "cl_mg_m2_d": r"\bcl\b|chlor|clor|salt|\bsal\b|salin",
}

NUM = r"(?<![A-Za-z])-?\d+(?:[.,]\d+)?"   # a number not glued to a letter: the 2 in "SO2" or "m2" does not count


def norm(text):
    """Lowercase and remove accents, so 'Limón' matches 'limon'."""
    return unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().lower()


def numbers_in(text):
    return {float(n.replace(",", ".")) for n in re.findall(NUM, text)}


def parse_json(text):
    """First {...} block in Qwen's reply, or {} if there is none or it is invalid."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}


def phrases(message):
    """Split a message at . ; : ! ? and at commas followed by a space (a decimal comma does not split)."""
    return [p for p in re.split(r"[;:!?\n]|[.,](?=\s|$)", message.lower()) if p.strip()]


def named_in_phrase(key, value, message):
    """True if the number appears in a phrase that also names its quantity (catches numbers put in the wrong field)."""
    return any(value in numbers_in(p) and re.search(FIELD_CUES[key], p + " " + norm(p)) for p in phrases(message))


def unit_in_message(x, message):
    """'m' or 'km' if the number x is written in the message followed by that unit, else None."""
    m = re.search(rf"(?<![\w.,]){re.escape(f'{x:g}')}\s*(km|m)\b", norm(message))
    return m.group(1) if m else None


def first_number(value):
    m = re.search(NUM, str(value))
    return float(m.group(0).replace(",", ".")) if m else None


def guard(raw, message):
    """Keep only what the message really says. Returns (facts, rejected)."""
    facts, rejected = dict.fromkeys(FIELDS), []
    nums, words = numbers_in(message), set(re.findall(r"[a-z]+", norm(message)))
    for key, value in raw.items():
        if value in (None, "", "null", "None"):
            continue
        if key in NUMERIC:
            v = first_number(value)
            facts[key] = v if v in nums and named_in_phrase(key, v, message) else None
        elif key == "environment":
            label = norm(value).strip()
            facts[key] = label if label in ENV_CUES and words & set(ENV_CUES[label]) else None
        elif key == "location":
            place = str(value).split(",")[0].strip()
            facts[key] = place if place and norm(place) in norm(message) else None
        elif key in ("distance_to_sea", "distance_to_sea_km"):
            key = "distance_to_sea_km"
            x = first_number(value)
            unit = unit_in_message(x, message) if x is not None else None
            if unit is None and x is not None and unit_in_message(round(x * 1000, 6), message) == "m":
                x, unit = round(x * 1000, 6), "m"           # Qwen converted "200 m" to "0.2 km": a conversion, not an invention
            facts[key] = (x / 1000 if unit == "m" else x) if unit else None
        else:
            continue
        if facts.get(key) is None:
            rejected.append((key, value))
    return facts, rejected


def extraction_messages(message):
    msgs = [{"role": "system", "content": EXTRACTION_SYSTEM}]
    for user, answer in FEW_SHOT:
        msgs += [{"role": "user", "content": user}, {"role": "assistant", "content": json.dumps(answer)}]
    return msgs + [{"role": "user", "content": message}]


def extract_facts(message):
    reply = ask_qwen(extraction_messages(message))
    facts, rejected = guard(parse_json(reply), message)
    return facts, rejected, reply


S_LEVELS = {"S0": (0, 3), "S1": (3, 60), "S2": (60, 300), "S3": (300, 1500)}
P_LEVELS = {"P0": (0, 4), "P1": (4, 24), "P2": (24, 80), "P3": (80, 200)}


def span(levels, first, last):
    return levels[first][0], levels[last][1]


def chloride_from_description(dist_km, environment):
    if dist_km is not None:
        if dist_km <= 0.2:
            return span(S_LEVELS, "S2", "S3"), f"{dist_km * 1000:.0f} m from the sea → ISO levels S2 to S3"
        if dist_km <= 1:
            return span(S_LEVELS, "S1", "S2"), f"{dist_km:.1f} km from the sea → ISO levels S1 to S2"
        if dist_km <= 10:
            return S_LEVELS["S1"], f"{dist_km:.0f} km from the sea → ISO level S1"
        return span(S_LEVELS, "S0", "S1"), f"{dist_km:.0f} km from the sea → ISO levels S0 to S1"
    if environment == "marine":
        return span(S_LEVELS, "S1", "S3"), "marine, distance unknown → ISO levels S1 to S3"
    if environment:
        return span(S_LEVELS, "S0", "S1"), f"{environment} (inland) → ISO levels S0 to S1"
    return None, None


def so2_from_description(environment):
    rules = {"rural": ("P0", "P0"), "urban": ("P0", "P1"), "marine": ("P0", "P1"), "industrial": ("P1", "P2")}
    if environment in rules:
        a, b = rules[environment]
        return span(P_LEVELS, a, b), f"{environment} → ISO level{'s ' + a + ' to ' + b if a != b else ' ' + a}"
    return None, None


def geomid(low, high):
    return float(np.sqrt(max(low, 0.5) * max(high, 0.5)))


@lru_cache(maxsize=256)
def geocode(place):
    """Coordinates of a place name (Open-Meteo geocoding); prefers Costa Rica. None if offline or not found."""
    try:
        r = requests.get("https://geocoding-api.open-meteo.com/v1/search",
                         params={"name": place, "count": 10, "language": "en", "format": "json"}, timeout=8)
        hits = r.json().get("results") or []
    except Exception:
        return None
    hits = sorted(hits, key=lambda h: h.get("country_code") != "CR")
    return (hits[0]["latitude"], hits[0]["longitude"], hits[0].get("country", "")) if hits else None


@lru_cache(maxsize=256)
def era5_climate(lat, lon):
    """Mean 2 m temperature and relative humidity for 2023 from the ERA5 archive (Open-Meteo). None if offline."""
    try:
        r = requests.get("https://archive-api.open-meteo.com/v1/archive",
                         params={"latitude": lat, "longitude": lon, "start_date": "2023-01-01",
                                 "end_date": "2023-12-31", "hourly": "temperature_2m,relative_humidity_2m",
                                 "timezone": "GMT"}, timeout=20)
        h = r.json()["hourly"]
        return float(np.nanmean(np.array(h["temperature_2m"], float))), \
            float(np.nanmean(np.array(h["relative_humidity_2m"], float)))
    except Exception:
        return None


def nearby(lat, lon, radius_km):
    """Measured sites within radius_km, nearest first."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat, lon, STATIONS["lat"].values, STATIONS["lon"].values))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    d = 6371 * 2 * np.arcsin(np.sqrt(a))
    out = STATIONS.assign(km=d)
    return out[out["km"] <= radius_km].sort_values("km")


def fill_gaps(facts):
    """Low / mid / high value and source for every model input."""
    filled = {}
    place = geocode(facts["location"]) if facts["location"] else None
    climate = era5_climate(place[0], place[1]) if place else None
    sites_climate = nearby(place[0], place[1], 100) if place else STATIONS.iloc[0:0]
    sites_pollution = nearby(place[0], place[1], 20) if place else STATIONS.iloc[0:0]

    for col, key, label, i in [(T_COL, "temperature_c", "temperature", 0), (RH_COL, "rh_pct", "humidity", 1)]:
        if facts[key] is not None:
            v = facts[key]
            filled[col] = dict(low=v, mid=v, high=v, source="stated by you")
        elif climate:
            v = climate[i]
            filled[col] = dict(low=v, mid=v, high=v, source=f"ERA5 2023 mean at {facts['location']}")
        elif len(sites_climate):
            s = sites_climate.iloc[0]
            filled[col] = dict(low=s[col], mid=s[col], high=s[col],
                               source=f"nearest measured site ({s['site']}, {s['km']:.0f} km)")
        else:
            lo, mid, hi = TRAIN_Q[col]
            filled[col] = dict(low=lo, mid=mid, high=hi, source="unknown: training 5 % to 95 % range")

    for col, key, describe, full in [
        (CL_COL, "cl_mg_m2_d", lambda: chloride_from_description(facts["distance_to_sea_km"], facts["environment"]),
         span(S_LEVELS, "S0", "S3")),
        (SO2_COL, "so2_mg_m2_d", lambda: so2_from_description(facts["environment"]), span(P_LEVELS, "P0", "P2")),
    ]:
        known = sites_pollution.dropna(subset=[col])
        rng, why = describe()
        if facts[key] is not None:
            v = facts[key]
            filled[col] = dict(low=v, mid=v, high=v, source="stated by you")
        elif len(known):
            v = float(known[col].median())
            filled[col] = dict(low=v / 2, mid=v, high=v * 2,
                               source=f"measured site {known.iloc[0]['site']} ({known.iloc[0]['km']:.0f} km), ×/÷ 2")
        elif rng:
            filled[col] = dict(low=rng[0], mid=geomid(*rng), high=rng[1], source=why)
        else:
            filled[col] = dict(low=full[0], mid=geomid(*full), high=full[1], source="unknown: full ISO range")
    filled["_place"] = place
    return filled


def iso_class(rate):
    for cls, upper in zip(ISO_CLASSES, ISO_UPPER):
        if rate <= upper:
            return cls


def predict_range(filled):
    corners = list(product(*[(filled[c]["low"], filled[c]["high"]) for c in FEATURES]))
    mid = [tuple(filled[c]["mid"] for c in FEATURES)]
    grid = pd.DataFrame(corners + mid, columns=FEATURES)     # 16 corner scenarios + the middle one (last row)
    estimates, lows, highs = {}, {lv: [] for lv in LEVELS}, {lv: [] for lv in LEVELS}
    for name, (predict_log, margins) in METHODS.items():
        p = np.asarray(predict_log(grid), float)
        estimates[name] = dict(centre=10 ** p[-1], centre_class=iso_class(10 ** p[-1]))
        for lv in LEVELS:
            lows[lv].append(10 ** (p.min() - margins[lv]))
            highs[lv].append(10 ** (p.max() + margins[lv]))
    ranges = {}
    for lv in LEVELS:
        low, high = min(lows[lv]), max(highs[lv])
        i_lo, i_hi = ISO_CLASSES.index(iso_class(low)), ISO_CLASSES.index(iso_class(high))
        ranges[lv] = dict(low=low, high=high, classes=ISO_CLASSES[i_lo:i_hi + 1])
    worst = max((e["centre_class"] for e in estimates.values()), key=ISO_CLASSES.index)
    outside = [c for c in FEATURES
               if filled[c]["source"] == "stated by you"
               and not TRAIN_Q.loc[0.05, c] <= filled[c]["mid"] <= TRAIN_Q.loc[0.95, c]]
    return dict(estimates=estimates, ranges=ranges, worst_class=worst, outside_training=outside)


ADVICE = {
    "C1": "Very low corrosivity: basic protection is usually enough.",
    "C2": "Low corrosivity: a standard anticorrosive paint system and routine inspections are usually enough.",
    "C3": "Medium corrosivity: use a full anticorrosive paint system or hot-dip galvanizing, with periodic inspections.",
    "C4": "High corrosivity: use hot-dip galvanizing or a high-durability system with a zinc-rich primer, and inspect more often.",
    "C5": "Very high corrosivity: use a duplex system (galvanizing plus paint) or a more resistant material, with frequent inspections.",
    "CX": "Extreme corrosivity: treat it as a special case (duplex systems or resistant alloys) and measure on site.",
}
LABELS = {T_COL: ("Temperature", "°C"), RH_COL: ("Relative humidity", "%"),
          SO2_COL: ("SO₂ deposition", "mg/(m²·d)"), CL_COL: ("Chloride deposition", "mg/(m²·d)")}
HOW_TO_MEASURE = {T_COL: "a temperature logger on site", RH_COL: "a humidity logger on site",
                  SO2_COL: "a sulfation plate, ISO 9225", CL_COL: "a wet candle, ISO 9225"}


def fmt(v):
    return f"{v:.0f}" if v >= 10 else f"{v:.1f}"


def fact_sheet(facts, filled, result, rejected):
    lines = ["Estimated first-year corrosion of carbon steel:"]
    for name, e in result["estimates"].items():
        lines.append(f"- {name}: {fmt(e['centre'])} µm/yr (ISO class {e['centre_class']})")
    lines.append("")
    for lv, label in zip(LEVELS, ["Likely range (50 % margin)", "Wide range (90 % margin)"]):
        r = result["ranges"][lv]
        lines.append(f"{label}: {fmt(r['low'])} to {fmt(r['high'])} µm/yr "
                     f"(ISO classes {r['classes'][0]} to {r['classes'][-1]})")
    lines += ["", "Inputs used:"]
    for col in FEATURES:
        f, (name, unit) = filled[col], LABELS[col]
        value = fmt(f["mid"]) if f["low"] == f["high"] else f"{fmt(f['low'])} to {fmt(f['high'])}"
        lines.append(f"- {name}: {value} {unit} ({f['source']})")
    widening = [c for c in FEATURES if filled[c]["low"] < filled[c]["high"]]   # inputs known only as a range
    lines += ["", "Both ranges include the error of the two methods at new sites, measured on independent test "
                  "sites. The wide range is wider mainly because a few test sites were missed by large factors."]
    if widening:
        lines.append("They also include the inputs that are only known as a range: "
                     + "; ".join(f"{LABELS[c][0]} ({HOW_TO_MEASURE[c]})" for c in widening)
                     + ". Measuring them would narrow both ranges.")
    if result["outside_training"]:
        names = [LABELS[c][0] for c in result["outside_training"]]
        lines += ["", f"Caution: {', '.join(names)} {'is' if len(names) == 1 else 'are'} outside the range of the "
                      "training data, so the model is extrapolating."]
    if rejected:
        lines += ["", "Ignored (not supported by your message): " + ", ".join(f"{k}={v}" for k, v in rejected)]
    lines += ["", f"General guidance for {result['worst_class']} (the higher of the two estimates): "
                  f"{ADVICE[result['worst_class']]}",
              "This is an estimate, not a site measurement."]
    return "\n".join(lines)


def qwen_wording(sheet, message):
    """Friendlier wording by Qwen; returns None if it adds any number that is not in the fact sheet."""
    reply = ask_qwen([
        {"role": "system", "content": "Rewrite the FACT SHEET as a short, friendly answer for an engineer, in the "
                                      "same language as the QUESTION. Use only the facts and numbers in the fact "
                                      "sheet. Do not add any number."},
        {"role": "user", "content": f"QUESTION: {message}\n\nFACT SHEET:\n{sheet}"},
    ], max_new_tokens=220)
    return reply if numbers_in(reply) <= numbers_in(sheet) else None


def chat(message, friendly=False):
    facts, rejected, _ = extract_facts(message)
    filled = fill_gaps(facts)
    result = predict_range(filled)
    sheet = fact_sheet(facts, filled, result, rejected)
    if friendly:
        wording = qwen_wording(sheet, message)
        return wording or sheet + "\n\n(Qwen's wording added numbers, so the fact sheet is shown.)"
    return sheet
