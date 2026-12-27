"""Build the web report: docs/index.html in English and docs/es/index.html in Spanish.

    python report.py            measure everything again (needs the data), then write the pages
    python report.py --pages    only write the pages from results.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from model import LIMIT, RAIN, WARN_FROM, WET_INCHES, is_unsafe, make_model, model_risk, place_history_risk

HERE = Path(__file__).parent
TEST_YEAR = 2025
WARNINGS = ["model", "history", "rule"]


def warnings(past: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Which tests each of the three methods would have warned about."""
    return pd.DataFrame(
        {
            "model": model_risk(past, new) >= WARN_FROM,
            "history": place_history_risk(past, new) >= WARN_FROM,
            "rule": (new["rain_48h"] > WET_INCHES).to_numpy(),
        },
        index=new.index,
    )


def score(tests: pd.DataFrame, warned: pd.DataFrame) -> dict:
    unsafe = is_unsafe(tests)
    methods = {
        name: {"caught": int(warned[name][unsafe].sum()), "false_alarms": int(warned[name][~unsafe].sum())}
        for name in WARNINGS
    }
    return {"unsafe": int(unsafe.sum()), "safe": int((~unsafe).sum()), **methods}


def measure(table: pd.DataFrame) -> dict:
    known = table.dropna(subset=RAIN)
    past, final = known[known["year"] < TEST_YEAR], known[known["year"] == TEST_YEAR]
    by_year = [
        warnings(past[past["year"] != year], past[past["year"] == year]) for year in sorted(past["year"].unique())
    ]
    fitted = make_model().fit(past, is_unsafe(past))
    columns, regression = fitted.steps[0][1], fitted.steps[1][1]
    scaler, places = columns.transformers_[0][1].steps[1][1], columns.transformers_[1][1].categories_[0]
    weights = regression.coef_[0]
    history = table[table["year"] < TEST_YEAR]
    names = table.drop_duplicates("site").sort_values("lat", ascending=False)
    return {
        "tests": len(table),
        "places": int(table["site"].nunique()),
        "years": [int(table["year"].min()), int(table["year"].max())],
        "earlier": score(past, pd.concat(by_year).loc[past.index]),
        "final": score(final, warnings(past, final)),
        "by_place": [
            {
                "site": row.site,
                "name": row.name_,
                "tests": int((history["site"] == row.site).sum()),
                "unsafe": int(is_unsafe(history[history["site"] == row.site]).sum()),
            }
            for row in names.rename(columns={"name": "name_"}).itertuples()
        ],
        # Everything the page needs to repeat the model's sum in the browser.
        "model": {
            "start": round(float(regression.intercept_[0]), 6),
            "rain": [
                {"weight": round(float(w), 6), "mean": round(float(m), 6), "scale": round(float(s), 6)}
                for w, m, s in zip(weights, scaler.mean_, scaler.scale_, strict=False)
            ],
            "place": {str(p): round(float(w), 6) for p, w in zip(places, weights[len(RAIN) :], strict=True)},
        },
    }


def risk(model: dict, site: str, rain: list[float]) -> float:
    """The model's sum by hand. `rain` is inches in the last 24 hours, 48 hours and 7 days."""
    points = model["start"] + model["place"].get(site, 0)
    for inches, part in zip(rain, model["rain"], strict=True):
        points += part["weight"] * (np.log1p(inches) - part["mean"]) / part["scale"]
    return float(1 / (1 + np.exp(-points)))


STYLE = """
:root{color-scheme:light dark;--page:#f9f9f9;--surface:#fff;--ink:#191919;--soft:#595959;--line:#d5d5d5;--bar:#257de0;--link:#1757ac;--note:#fff4dc}
@media (prefers-color-scheme:dark){:root{--page:#0b0b0b;--surface:#191919;--ink:#efefef;--soft:#b0b0b0;--line:#444;--bar:#338ced;--link:#84b9f3;--note:#33280f}}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);font:1.0625rem/1.6 system-ui,sans-serif}
.skip{position:absolute;left:-999px}.skip:focus{left:1rem;top:1rem;background:var(--surface);padding:.5rem 1rem}
header,main,footer{max-width:46rem;margin:auto;padding:1.25rem}
h1{font-size:clamp(1.7rem,5vw,2.4rem);line-height:1.2;margin:1rem 0 .5rem}h2{font-size:1.4rem;margin:2.25rem 0 .5rem}
a{color:var(--link)}:focus-visible{outline:3px solid var(--link);outline-offset:3px}
.lead{font-size:1.2rem}.soft{color:var(--soft)}
.note{background:var(--note);border-left:4px solid #b36b00;padding:.75rem 1rem;border-radius:4px}
.card{margin:1.25rem 0;background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:1.25rem}
figcaption,legend{font-weight:600;padding:0}fieldset{min-width:0}
.bars{list-style:none;margin:1rem 0 0;padding:0}.bars li{display:grid;grid-template-columns:minmax(0,15rem) 1fr;gap:0 .75rem;align-items:center;margin-bottom:.35rem}
.track{display:flex;align-items:center;gap:.5rem;border-left:1px solid var(--soft)}
.fill{height:18px;border-radius:0 4px 4px 0;background:var(--bar);flex:0 0 calc(var(--w)*.8)}.track b{font-variant-numeric:tabular-nums}
label{display:block;margin-top:1rem}output{font-weight:600}select,input{font:inherit;width:100%}select{padding:.45rem;border:1px solid var(--soft);border-radius:4px;background:var(--surface);color:var(--ink)}
input[type=range]{accent-color:var(--bar);height:1.75rem}
.answer{font-size:1.2rem;margin:1.25rem 0 0}.answer strong{font-size:2rem}
.scroll{overflow-x:auto;margin:1.25rem 0}table{border-collapse:collapse;width:100%;background:var(--surface);font-variant-numeric:tabular-nums}
caption{text-align:left;font-weight:600;padding:.5rem 0}th,td{border-bottom:1px solid var(--line);padding:.5rem .6rem;text-align:left;vertical-align:top}
@media (max-width:32rem){.bars li{grid-template-columns:1fr}}
@media (forced-colors:active){.fill{forced-color-adjust:none}}
"""

SCRIPT = """
const model = MODEL, words = WORDS, form = document.querySelector("form"), box = document.querySelector("#explore");
const amount = (inches) => words.metric ? Math.round(inches * 25.4) + " mm" : inches.toFixed(1) + " in";
function update() {
  const rain = ["day", "before", "week"].map((id) => Number(form[id].value));
  ["day", "before", "week"].forEach((id, i) => {
    form.querySelector("output[for=" + id + "]").value = amount(rain[i]);
    form[id].setAttribute("aria-valuetext", amount(rain[i]));
  });
  const totals = [rain[0], rain[0] + rain[1], rain[0] + rain[1] + rain[2]];
  let points = model.start + (model.place[form.site.value] || 0);
  model.rain.forEach((part, i) => { points += part.weight * (Math.log1p(totals[i]) - part.mean) / part.scale; });
  const risk = 1 / (1 + Math.exp(-points));
  form.querySelector("#risk").textContent = Math.round(risk * 100) + words.percent;
  form.querySelector("#says").textContent = risk >= words.from ? words.warn : words.calm;
}
form.addEventListener("input", update);
form.addEventListener("submit", (event) => event.preventDefault());
box.hidden = false;
update();
"""

ENGLISH = {
    "lang": "en",
    "percent": "%",
    "title": "Can rain tell you when the Connecticut River is too dirty to swim?",
    "about": "A study of {tests} water tests that compares a small model with simpler warnings.",
    "other": '<a href="es/" lang="es" hreflang="es">En español</a>',
    "skip": "Skip to the report",
    "lead": "Mostly, yes. In 2025, a year kept hidden until the end, the model warned about {caught} of {unsafe} unsafe tests. The price is many false alarms.",
    "data": "{tests} water tests at {places} places in Vermont, Massachusetts and Connecticut, {first} to {last}.",
    "code": "Code and method",
    "safety": "<strong>This is a study, not a safety forecast.</strong> Don’t use it to decide whether to swim. Look up current results at the Connecticut River Conservancy’s <a href=\"https://www.isitclean.us\">Is It Clean?</a>",
    "try": "Try the model",
    "try_text": "Choose a place and how much it rained. The page repeats the model’s sum in your browser.",
    "legend": "Place and rain",
    "place": "Place, from north to south",
    "day": "Rain in the last 24 hours",
    "before": "Rain in the 24 hours before that",
    "week": "Rain in the 5 days before that",
    "risk": "Risk of an unsafe test:",
    "warn": "The model would warn, because the risk is 15% or more.",
    "calm": "The model would not warn. That doesn’t mean the water is safe.",
    "results": "How well it works",
    "results_text": "“Unsafe” means {limit} or more E. coli bacteria in 100 mL, the Conservancy’s limit for swimming. Each method was scored on two things: the unsafe tests it caught, and the safe tests it warned about for nothing.",
    "figure": "Unsafe tests caught, 2012 to 2024",
    "table_final": "The final test: 2025",
    "table_earlier": "Earlier years: each year predicted from the others",
    "head": ["Warning based on", "Unsafe tests caught", "False alarms"],
    "of": "{share} ({n} of {all})",
    "methods": {"model": "The model: place and rain", "history": "Each place’s own wet and dry history", "rule": "More than 0.1 inch of rain in 48 hours"},
    "compare": "Eighteen unsafe tests are too few to prove a lead of two. The earlier years are stronger evidence, because they hold {many} unsafe tests.",
    "where": "Where the river is dirty most often",
    "where_figure": "Share of tests that were unsafe, 2012 to 2024, from north to south",
    "where_text": "Some places were tested for 13 years and others for only two, so compare them with care.",
    "learned": "What came out of it",
    "learned_items": [
        "<strong>The place matters most.</strong> Rain alone was no better than the simple rule.",
        "<strong>River flow added almost nothing</strong> once rain and place were known.",
        "<strong>The simple model was as good as boosted trees</strong>, and it is easier to explain.",
        "<strong>All three misses in 2025 followed two nearly dry days.</strong> A model that watches rain can’t see dirt that comes without it.",
    ],
    "limits": "Limits",
    "limit_items": [
        "Tests were mostly taken on Thursday mornings from late May to early October.",
        "Rain comes from the nearest long-running weather station, not from the test place itself.",
        "The 2025 test can be used only once. A changed model needs a new hidden year.",
    ],
    "sources": "Data: Connecticut River Conservancy volunteers and lab, through the <a href=\"https://doi.org/10.5066/P9QRKUVJ\">Water Quality Portal</a>, and NOAA <a href=\"https://doi.org/10.7289/V5D21VHZ\">GHCN-Daily</a>. This study isn’t affiliated with the Conservancy.",
}

SPANISH = {
    "lang": "es",
    "percent": " %",
    "title": "¿Puede la lluvia avisar de cuándo el río Connecticut está demasiado sucio para bañarse?",
    "about": "Un estudio de {tests} análisis de agua que compara un modelo pequeño con avisos más sencillos.",
    "other": '<a href="../" lang="en" hreflang="en">In English</a>',
    "skip": "Ir al informe",
    "lead": "En general, sí. En 2025, un año reservado hasta el final, el modelo avisó de {caught} de los {unsafe} análisis no aptos. A cambio, da muchas falsas alarmas.",
    "data": "{tests} análisis de agua en {places} lugares de Vermont, Massachusetts y Connecticut, de {first} a {last}.",
    "code": "Código y método (en inglés)",
    "safety": "<strong>Esto es un estudio, no un aviso de seguridad.</strong> No lo uses para decidir si bañarte. Consulta los resultados actuales en <a href=\"https://www.isitclean.us\">Is It Clean?</a>, de la Connecticut River Conservancy.",
    "try": "Prueba el modelo",
    "try_text": "Elige un lugar y cuánto ha llovido. La página repite el cálculo del modelo en tu navegador.",
    "legend": "Lugar y lluvia",
    "place": "Lugar, de norte a sur",
    "day": "Lluvia en las últimas 24 horas",
    "before": "Lluvia en las 24 horas anteriores",
    "week": "Lluvia en los 5 días anteriores a esos",
    "risk": "Riesgo de un análisis no apto:",
    "warn": "El modelo avisaría, porque el riesgo es del 15 % o más.",
    "calm": "El modelo no avisaría. Eso no significa que el agua sea segura.",
    "results": "Qué tal funciona",
    "results_text": "«No apto» significa {limit} o más bacterias E. coli en 100 ml, el límite de la Conservancy para el baño. De cada método se midieron dos cosas: los análisis no aptos que detectó y los análisis aptos en los que avisó sin motivo.",
    "figure": "Análisis no aptos detectados, de 2012 a 2024",
    "table_final": "La prueba final: 2025",
    "table_earlier": "Años anteriores: cada año, predicho a partir de los demás",
    "head": ["Aviso basado en", "No aptos detectados", "Falsas alarmas"],
    "of": "{share} ({n} de {all})",
    "methods": {"model": "El modelo: lugar y lluvia", "history": "El historial de cada lugar, con lluvia y sin ella", "rule": "Más de 2,5 mm de lluvia en 48 horas"},
    "compare": "Dieciocho análisis no aptos son muy pocos para demostrar una ventaja de dos. Los años anteriores son una prueba más sólida, porque reúnen {many}.",
    "where": "Dónde está sucio el río más a menudo",
    "where_figure": "Porcentaje de análisis no aptos, de 2012 a 2024, de norte a sur",
    "where_text": "Algunos lugares se analizaron durante 13 años y otros solo dos, así que conviene compararlos con cuidado.",
    "learned": "Qué se ha aprendido",
    "learned_items": [
        "<strong>Lo que más importa es el lugar.</strong> La lluvia por sí sola no fue mejor que la regla sencilla.",
        "<strong>El caudal del río no aportó casi nada</strong> una vez conocidos la lluvia y el lugar.",
        "<strong>El modelo sencillo fue tan bueno como otro más complejo</strong> (árboles de decisión potenciados), y es más fácil de explicar.",
        "<strong>Los tres fallos de 2025 llegaron tras dos días casi secos.</strong> Un modelo que mira la lluvia no ve la suciedad que llega sin ella.",
    ],
    "limits": "Límites",
    "limit_items": [
        "Casi todos los análisis se hicieron los jueves por la mañana, de finales de mayo a principios de octubre.",
        "La lluvia es la de la estación meteorológica más cercana con un registro largo, no la del propio lugar.",
        "La prueba de 2025 solo se puede usar una vez. Si el modelo cambia, hará falta otro año reservado.",
    ],
    "sources": "Datos: voluntarios y laboratorio de la Connecticut River Conservancy, a través del <a href=\"https://doi.org/10.5066/P9QRKUVJ\">Water Quality Portal</a>, y <a href=\"https://doi.org/10.7289/V5D21VHZ\">GHCN-Daily</a>, de la NOAA. Este estudio no está vinculado a la Conservancy.",
}


def page(d: dict, t: dict) -> str:
    spanish = t["lang"] == "es"
    number = (lambda n: str(n)) if spanish else (lambda n: f"{n:,}")  # Spanish writes 1935 without a separator
    share = lambda part, whole: f"{part / whole * 100:.0f}{t['percent']}"
    facts = {"tests": number(d["tests"]), "places": d["places"], "first": d["years"][0], "last": d["years"][1],
             "caught": d["final"]["model"]["caught"], "unsafe": d["final"]["unsafe"], "limit": LIMIT, "many": d["earlier"]["unsafe"]}

    def table(caption: str, s: dict) -> str:
        cell = lambda n, whole: t["of"].format(share=share(n, whole), n=number(n), all=number(whole))
        rows = "".join(
            f'<tr><th scope="row">{t["methods"][m]}</th><td>{cell(s[m]["caught"], s["unsafe"])}</td>'
            f'<td>{cell(s[m]["false_alarms"], s["safe"])}</td></tr>' for m in WARNINGS)
        head = "".join(f'<th scope="col">{h}</th>' for h in t["head"])
        return (f'<div class="scroll" role="region" aria-label="{caption}" tabindex="0"><table><caption>{caption}</caption>'
                f"<thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>")

    def bars(rows: list[tuple[str, int, int]]) -> str:
        return '<ul class="bars">' + "".join(
            f'<li><span>{name}</span><span class="track" title="{t["of"].format(share=share(n, of), n=n, all=of)}">'
            f'<span class="fill" style="--w:{n / of * 100:.1f}%"></span><b>{share(n, of)}</b></span></li>' for name, n, of in rows) + "</ul>"

    def slider(name: str, top: float) -> str:
        return (f'<label for="{name}">{t[name]}: <output for="{name}"></output></label>'
                f'<input type="range" id="{name}" name="{name}" min="0" max="{top}" step="0.1" value="0">')

    known = set(d["model"]["place"])
    options = "".join(f'<option value="{p["site"]}">{p["name"]}</option>' for p in d["by_place"] if p["site"] in known)
    words = {"metric": spanish, "percent": t["percent"], "from": WARN_FROM, "warn": t["warn"], "calm": t["calm"]}
    script = SCRIPT.replace("MODEL", json.dumps(d["model"])).replace("WORDS", json.dumps(words, ensure_ascii=False))
    items = lambda key: "".join(f"<li>{x}</li>" for x in t[key])
    return f"""<!DOCTYPE html>
<html lang="{t['lang']}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{t['title']}</title>
<meta name="description" content="{t['about'].format(**facts)}">
<style>{STYLE}</style>
</head>
<body>
<a class="skip" href="#main">{t['skip']}</a>
<header>
<p>{t['other']}</p>
<h1>{t['title']}</h1>
<p class="lead">{t['lead'].format(**facts)}</p>
<p class="soft">{t['data'].format(**facts)} <a href="https://github.com/EduardoSDV/connecticut-river-water">{t['code']}</a></p>
<p class="note">{t['safety']}</p>
</header>
<main id="main">
<div id="explore" hidden>
<h2>{t['try']}</h2>
<p>{t['try_text']}</p>
<form class="card">
<fieldset style="border:0;margin:0;padding:0">
<legend>{t['legend']}</legend>
<label for="site">{t['place']}</label><select id="site" name="site">{options}</select>
{slider('day', 3)}
{slider('before', 3)}
{slider('week', 4)}
</fieldset>
<p class="answer" role="status">{t['risk']} <strong id="risk"></strong><br><span id="says"></span></p>
</form>
</div>
<h2>{t['results']}</h2>
<p>{t['results_text'].format(**facts)}</p>
{table(t['table_final'], d['final'])}
{table(t['table_earlier'], d['earlier'])}
<figure class="card"><figcaption>{t['figure']}</figcaption>
{bars([(t['methods'][m], d['earlier'][m]['caught'], d['earlier']['unsafe']) for m in WARNINGS])}</figure>
<p>{t['compare'].format(**facts)}</p>
<h2>{t['where']}</h2>
<figure class="card"><figcaption>{t['where_figure']}</figcaption>
{bars([(p['name'], p['unsafe'], p['tests']) for p in d['by_place'] if p['tests']])}</figure>
<p class="soft">{t['where_text']}</p>
<h2>{t['learned']}</h2>
<ul>{items('learned_items')}</ul>
<h2>{t['limits']}</h2>
<ul>{items('limit_items')}</ul>
</main>
<footer class="soft"><p>{t['sources']}</p></footer>
<script>{script}</script>
</body>
</html>
"""


def write_pages(results: dict) -> None:
    for path, words in ((HERE / "docs/index.html", ENGLISH), (HERE / "docs/es/index.html", SPANISH)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(page(results, words), encoding="utf-8", newline="\n")


def main() -> None:
    saved = HERE / "results.json"
    if "--pages" not in sys.argv:
        table = pd.read_csv(HERE / "data/clean/water_tests.csv", parse_dates=["date"])
        saved.write_text(json.dumps(measure(table), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    write_pages(json.loads(saved.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
