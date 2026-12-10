"""Synthetic training data for the extraction task (message -> JSON), English and Spanish.

Every example is built from phrases, so the expected JSON is known exactly. The generator
avoids the places and the sentences of the 20 hand-written test messages, and it adds traps:
numbers that belong to no field (heights, years, floors), unknown values ("no sé el SO2"),
and messages with no data at all.
"""
import json
import random

KEYS = ["location", "temperature_c", "rh_pct", "so2_mg_m2_d", "cl_mg_m2_d", "environment", "distance_to_sea"]

# Places NOT used in the 20 test messages
PLACES = ["Nicoya", "Jacó", "Tamarindo", "Siquirres", "Guápiles", "Grecia", "Naranjo", "San Ramón", "Palmares",
          "Atenas", "Orotina", "Esparza", "Cañas", "Tilarán", "Bagaces", "Santa Cruz", "Sámara", "Dominical",
          "Uvita", "Ciudad Neily", "San Vito", "Paquera", "Montezuma", "Puerto Viejo", "Cahuita", "Tortuguero",
          "Los Chiles", "La Fortuna", "Zarcero", "Escazú", "Santa Ana", "Desamparados", "Curridabat", "Tibás",
          "Moravia", "Paraíso", "Orosí", "Tres Ríos", "Matina", "Parrita", "Buenos Aires", "Coto Brus",
          "Valparaíso", "Cartagena", "Veracruz", "Colón", "Guayaquil", "Lima", "Barcelona", "Lisbon", "Da Nang",
          "Houston", "Rotterdam", "Mazatlán"]

STRUCT_EN = ["a bridge", "a steel tower", "a warehouse", "a metal roof", "a water tank", "a pipeline", "an antenna",
             "a school roof", "a hospital annex", "a greenhouse frame", "an electrical substation", "a hangar",
             "a steel fence", "a footbridge", "a light pole", "a storage shed", "a steel frame building"]
STRUCT_ES = ["un puente", "una torre de acero", "una bodega", "un techo metálico", "un tanque de agua", "una tubería",
             "una antena", "el techo de una escuela", "un anexo del hospital", "una estructura de invernadero",
             "una subestación eléctrica", "un hangar", "una cerca de acero", "un puente peatonal", "un poste de luz",
             "un galpón", "un edificio de marcos de acero"]

# Environment phrases: every one contains a word the guard accepts as a cue
ENV_EN = {"marine": ["near the coast", "by the sea", "on the beach", "at a seaside pier", "on the shore"],
          "industrial": ["in an industrial park", "next to a factory", "inside a refinery", "at a cement plant"],
          "urban": ["in the city center", "downtown", "in an urban area", "in the city"],
          "rural": ["in a rural area", "on a farm", "in the countryside", "in a rural community"]}
ENV_ES = {"marine": ["cerca de la costa", "frente al mar", "en la playa", "en un muelle", "en la orilla del mar"],
          "industrial": ["en una zona industrial", "junto a una fábrica", "en una refinería", "en una planta de cemento"],
          "urban": ["en el centro de la ciudad", "en el centro urbano", "en la ciudad"],
          "rural": ["en una zona rural", "en una finca", "en el campo"]}

# Distance phrases ({d} already includes the unit, always written as m or km)
DIST_EN = ["{d} from the sea", "about {d} from the beach", "{d} from the coast", "located {d} from the shore"]
DIST_ES = ["a {d} del mar", "a unos {d} de la playa", "a {d} de la costa"]

# Field phrases ({v} is the number as written)
T_EN = ["temperature {v} °C", "{v} °C on average", "{v} degrees", "mean temperature of {v} °C", "T = {v} °C"]
T_ES = ["temperatura de {v} °C", "{v} grados", "temperatura promedio de {v} grados", "unos {v} °C"]
RH_EN = ["humidity {v} %", "{v}% relative humidity", "RH {v} %", "{v} percent humidity", "relative humidity of {v} %"]
RH_ES = ["humedad de {v} %", "HR de {v} %", "humedad relativa {v} %", "{v} % de humedad"]
SO2_EN = ["SO2 {v}", "SO2 deposition {v} mg/m2/d", "sulfur dioxide {v} mg/(m2·d)", "an SO2 of {v}"]
SO2_ES = ["SO2 de {v}", "depósito de SO2 de {v} mg/m2/d", "dióxido de azufre {v}"]
CL_EN = ["chlorides {v}", "chloride deposition {v} mg/m2/d", "salt deposition of {v}", "Cl {v} mg/(m2·d)"]
CL_ES = ["cloruros de {v}", "depósito de cloruros {v} mg/m2/d", "salinidad de {v}", "cloruro {v}"]

UNKNOWN_EN = {"so2_mg_m2_d": "I don't know the SO2", "cl_mg_m2_d": "the chloride level is unknown",
              "rh_pct": "no humidity data", "temperature_c": "I don't have the temperature"}
UNKNOWN_ES = {"so2_mg_m2_d": "no sé el SO2", "cl_mg_m2_d": "no conozco los cloruros",
              "rh_pct": "no tengo la humedad", "temperature_c": "no sé la temperatura"}

# Numbers that belong to no field
TRAP_EN = ["the tower is {n} m tall", "it was built in {y}", "it has {f} floors", "design life of {l} years",
           "the span is {n} m long", "budget of {k} thousand dollars"]
TRAP_ES = ["la torre mide {n} m de alto", "se construyó en {y}", "tiene {f} pisos", "vida útil de {l} años",
           "el claro mide {n} m", "presupuesto de {k} mil dólares"]

OPEN_EN = ["I'm designing {s}{where}", "We have {s}{where}", "Corrosion estimate for {s}{where}", "{S}{where}",
           "There is {s}{where}", "Planning {s}{where}"]
OPEN_ES = ["Estoy diseñando {s}{where}", "Tenemos {s}{where}", "Necesito estimar la corrosión de {s}{where}",
           "{S}{where}", "Hay {s}{where}", "Vamos a construir {s}{where}"]
ASK_EN = ["What corrosion should I expect?", "How fast will it corrode?", "Which protection do I need?"]
ASK_ES = ["¿Qué corrosión esperaría?", "¿Qué tan rápido se corroe?", "¿Qué protección necesito?"]


def num(rng, lo, hi, decimals=0, comma=False):
    v = round(rng.uniform(lo, hi), decimals)
    if decimals and v == int(v):              # write 14, not 14.0
        decimals, v = 0, int(v)
    text = f"{v:.{decimals}f}"
    if comma:
        text = text.replace(".", ",")
    return (int(v) if decimals == 0 else v), text


def example(rng):
    es = rng.random() < 0.5
    out = dict.fromkeys(KEYS)
    phrases = []

    # opening: structure, place, environment
    struct = rng.choice(STRUCT_ES if es else STRUCT_EN)
    env = rng.choice([None, None, "marine", "industrial", "urban", "rural"])
    where = ""
    if rng.random() < 0.85:
        place = rng.choice(PLACES)
        out["location"] = place
        where = f" en {place}" if es else f" in {place}"
    env_text = ""
    if env:
        env_text = " " + rng.choice((ENV_ES if es else ENV_EN)[env])
        out["environment"] = env
    opening = rng.choice(OPEN_ES if es else OPEN_EN)
    opening = opening.replace("{where}", env_text + where).replace("{s}", struct).replace("{S}", struct[0].upper() + struct[1:])
    phrases.append(opening)

    # distance to the sea
    if rng.random() < 0.3:
        if rng.random() < 0.5 or env == "marine":
            v, t = num(rng, 20, 900)
            d = f"{t} m"
            dist_km = v / 1000
        else:
            v, t = num(rng, 1, 60, rng.choice([0, 0, 1]))
            d = f"{t} km"
            dist_km = v
        phrases.append(rng.choice(DIST_ES if es else DIST_EN).format(d=d))
        out["distance_to_sea"] = d
        if out["environment"] is None and dist_km <= 5:
            out["environment"] = "marine"          # "from the sea" or "de la playa" is the cue

    # numeric fields in random order
    fields = [("temperature_c", (T_ES if es else T_EN), (12, 32), [0, 0, 1]),
              ("rh_pct", (RH_ES if es else RH_EN), (55, 95), [0, 0, 1]),
              ("so2_mg_m2_d", (SO2_ES if es else SO2_EN), (1, 90), [0, 0, 1]),
              ("cl_mg_m2_d", (CL_ES if es else CL_EN), (2, 900), [0, 0, 0, 1])]
    rng.shuffle(fields)
    for key, templates, (lo, hi), decs in fields:
        r = rng.random()
        if r < 0.45:
            v, t = num(rng, lo, hi, rng.choice(decs), comma=es and rng.random() < 0.5)
            phrases.append(rng.choice(templates).format(v=t))
            out[key] = v
        elif r < 0.55:
            phrases.append((UNKNOWN_ES if es else UNKNOWN_EN)[key])

    # trap numbers
    if rng.random() < 0.35:
        trap = rng.choice(TRAP_ES if es else TRAP_EN)
        phrases.append(trap.format(n=rng.randint(5, 80), y=rng.randint(1970, 2024), f=rng.randint(2, 12),
                                   l=rng.choice([25, 30, 40, 50]), k=rng.randint(20, 900)))

    first, rest = phrases[0], phrases[1:]
    rng.shuffle(rest)
    joiner = rng.choice([", ", ". ", "; "])
    if joiner == ". ":
        rest = [r[0].upper() + r[1:] for r in rest]
    text = first + (joiner if rest else "") + joiner.join(rest)
    text = text[0].upper() + text[1:] + "."
    if rng.random() < 0.3:
        text += " " + rng.choice(ASK_ES if es else ASK_EN)
    return text, out


def build(n, seed, exclude=()):
    rng = random.Random(seed)
    seen, rows = set(exclude), []
    while len(rows) < n:
        text, out = example(rng)
        if text in seen:
            continue
        seen.add(text)
        rows.append({"message": text, "json": out})
    return rows


if __name__ == "__main__":
    train = build(400, seed=1)
    val = build(60, seed=2, exclude=[r["message"] for r in train])
    for name, rows in (("train", train), ("val", val)):
        with open(f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(train), len(val))
    for r in train[:8]:
        print(r["message"], "->", json.dumps(r["json"], ensure_ascii=False))
