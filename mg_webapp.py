"""A small local web app: pick a CSV in the browser and get a report or 3D charts.

Standard library only. It listens on 127.0.0.1, so other devices cannot reach it.
"""
import html
import os
import tempfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, quote, urlparse

LIMIT = 5_000_000
MODEL = {}  # the last what-if model, kept in memory only

WHATIF = """<!DOCTYPE html><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>:root{color-scheme:light dark}body{font-family:system-ui;margin:16px auto;max-width:600px;padding:0 12px}
input,button{font-size:16px;padding:8px;margin:4px 0;width:100%;box-sizing:border-box}</style>
<h2>ਜੇ-ਤਾਂ ਅਨੁਮਾਨ</h2><p>INFO</p><form id="f">FIELDS<button>ਅਨੁਮਾਨ ਲਾਓ</button></form><h3 id="result" style="white-space:pre-line"></h3>
<script>
document.getElementById("f").onsubmit = async e => {
  e.preventDefault();
  const out = document.getElementById("result");
  try {
    const r = await fetch(location.origin + "/predict", { method: "POST", headers: { "X-ML-App": "1" },
      body: new URLSearchParams(new FormData(e.target)) });
    out.textContent = await r.text();
  } catch (err) { out.textContent = "ਸਰਵਰ ਨਾਲ ਸੰਪਰਕ ਨਹੀਂ ਹੋਇਆ।"; }
};
</script>"""


def make_whatif(csv, target):
    """Train a random forest and return a form with one field per feature."""
    import pandas as pd
    from mglearn import automl
    X, y = automl.load_csv(csv, target)
    X = automl._prepare(X)
    pipe, score, kind = automl.fit_model(X, y, "forest")
    numeric = [pd.api.types.is_numeric_dtype(X[c]) for c in X.columns]
    MODEL.update(base={c: (X[c].median() if numeric[i] else X[c].mode().iloc[0]) for i, c in enumerate(X.columns)},
                 model=pipe, columns=list(X.columns), numeric=numeric, target=target)
    fields = ""
    for i, c in enumerate(X.columns):
        value = X[c].median() if numeric[i] else X[c].mode().iloc[0]
        extra = 'type="number" step="any"' if numeric[i] else ""
        fields += (f'<label>{html.escape(str(c))}<input name="f{i}" {extra} '
                   f'value="{html.escape(str(value))}"></label>')
    metric = "accuracy" if kind == "classification" else "R²"
    info = f"{html.escape(target)} · cross-validation {metric} {score:.2f}"
    return WHATIF.replace("INFO", info).replace("FIELDS", fields)


def predict_one(form):
    """Predict from the urlencoded what-if form; empty fields count as missing."""
    import numpy as np
    import pandas as pd
    if not MODEL:
        raise ValueError("ਪਹਿਲਾਂ what-if ਮਾਡਲ ਬਣਾਓ")
    values = parse_qs(form)
    row = {}
    for i, c in enumerate(MODEL["columns"]):
        text = values.get(f"f{i}", [""])[0].strip()
        if MODEL["numeric"][i]:
            row[c] = [float(text) if text else np.nan]
        else:
            row[c] = pd.Series([text or np.nan], dtype=object)
    frame = pd.DataFrame(row)
    model = MODEL["model"]
    result = model.predict(frame)[0]
    # Effect of a column: how the output changes against a typical value of that column.
    if hasattr(model, "predict_proba"):
        index = list(model.classes_).index(result)
        score = lambda f: model.predict_proba(f)[0][index]
    else:
        score = lambda f: model.predict(f)[0]
    now = score(frame)
    effects = []
    for c in MODEL["columns"]:
        typical = frame.copy()
        typical[c] = MODEL["base"][c]
        effects.append((now - score(typical), str(c)))
    effects.sort(key=lambda e: abs(e[0]), reverse=True)
    reasons = "\n".join(f"{name}: {value:+.3g}" for value, name in effects[:5])
    return f"{MODEL['target']}: {result}\n\nਕਾਰਨ (ਆਮ ਮੁੱਲ ਦੇ ਮੁਕਾਬਲੇ):\n{reasons}"

FORM = """<!DOCTYPE html><html lang="pa"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ML ਐਪ</title>
<style>:root{color-scheme:light dark}body{font-family:system-ui;margin:16px auto;max-width:600px;padding:0 12px}
input,select,button{font-size:16px;padding:8px;margin:6px 0;width:100%;box-sizing:border-box}</style></head><body>
<button id="lang">English</button>
<h2>ML ਐਪ</h2>
<button id="demo">ਨਮੂਨਾ ਡੇਟਾ ਨਾਲ ਅਜ਼ਮਾਓ</button>
<label>CSV ਫ਼ਾਈਲ<input type="file" id="file" accept=".csv"></label>
<label>ਕਾਲਮ (target / forecast)<select id="target"></select></label>
<button data-task="fill">ਖਾਲੀ target ਭਰੋ</button>
<button data-task="whatif">ਜੇ-ਤਾਂ ਅਨੁਮਾਨ</button>
<button data-task="report">ਰਿਪੋਰਟ ਬਣਾਓ</button>
<button data-task="plot3d">3D ਚਾਰਟ ਬਣਾਓ</button>
<button data-task="inspect">ਕਾਲਮਾਂ ਦੀ ਜਾਂਚ</button>
<button data-task="compare">ਮਾਡਲਾਂ ਦੀ ਤੁਲਨਾ</button>
<button data-task="cluster">ਗਰੁੱਪ ਬਣਾਓ</button>
<button data-task="outliers">ਅਜੀਬ ਕਤਾਰਾਂ</button>
<button data-task="forecast">ਭਵਿੱਖਬਾਣੀ</button>
<p id="msg"></p>
<script>
const $ = id => document.getElementById(id);
let csv = "";
const EN = { demo: "Try with sample data", fill: "Fill empty target", whatif: "What-if prediction",
  report: "Make report", plot3d: "Make 3D charts", inspect: "Check columns", compare: "Compare models",
  cluster: "Make groups", outliers: "Unusual rows", forecast: "Forecast" };
let english = false;
const buttons = [...document.querySelectorAll("button:not(#lang)")];
const punjabi = buttons.map(b => b.textContent);
// Changes the buttons on this page; result pages stay in Punjabi.
$("lang").onclick = () => {
  english = !english;
  buttons.forEach((b, i) => b.textContent = english ? EN[b.dataset.task || b.id] : punjabi[i]);
  $("lang").textContent = english ? "ਪੰਜਾਬੀ" : "English";
};
function load(text) {
  csv = text;
  const head = csv.replace(/^\\ufeff/, "").split(/\\r?\\n/)[0];
  const names = head.match(/("([^"]|"")*"|[^,]*)(,|$)/g).map(s => s.replace(/,$/, ""))
    .map(s => s.startsWith('"') ? s.slice(1, -1).replace(/""/g, '"') : s).filter(Boolean);
  $("target").replaceChildren(...names.map(n => new Option(n, n)));
  $("target").selectedIndex = names.length - 1;
}
$("file").onchange = async () => load(await $("file").files[0].text());
// Made-up house data: price depends on area and rooms.
$("demo").onclick = () => {
  const rows = ["area,rooms,price"];
  for (let i = 0; i < 60; i++) {
    const area = 500 + (i * 137) % 1500, rooms = 1 + i % 4;
    rows.push([area, rooms, area * 30 + rooms * 5000 + (i * 7919) % 4000].join(","));
  }
  load(rows.join("\\n"));
  $("msg").textContent = "ਨਮੂਨਾ ਡੇਟਾ ਤਿਆਰ ਹੈ। ਕੋਈ ਬਟਨ ਦਬਾਓ।";
};
document.querySelectorAll("button[data-task]").forEach(b => b.onclick = async () => {
  if (!csv) return $("msg").textContent = "ਪਹਿਲਾਂ CSV ਚੁਣੋ।";
  $("msg").textContent = "ਕੰਮ ਚੱਲ ਰਿਹਾ ਹੈ…";
  const q = new URLSearchParams({ task: b.dataset.task, target: $("target").value });
  try {
    const r = await fetch("/run?" + q, { method: "POST", headers: { "X-ML-App": "1" }, body: csv });
    const body = await r.text();
    if (!r.ok) return $("msg").textContent = "ਗਲਤੀ: " + body;
    location.href = URL.createObjectURL(new Blob([body], { type: "text/html;charset=utf-8" }));
  } catch (e) { $("msg").textContent = "ਸਰਵਰ ਨਾਲ ਸੰਪਰਕ ਨਹੀਂ ਹੋਇਆ।"; }
});
</script></body></html>"""


def run_task(task, target, data):
    """Return the result page (str) for CSV bytes."""
    import matplotlib
    matplotlib.use("Agg")
    from mglearn import automl, plot3d
    with tempfile.TemporaryDirectory() as folder:
        csv, out = os.path.join(folder, "data.csv"), os.path.join(folder, "out.html")
        with open(csv, "wb") as f:
            f.write(data)
        if task == "report":
            automl.write_report(csv, target, out)
        elif task == "plot3d":
            plot3d.render(plot3d.make_plots(*automl.load_csv(csv, target)), out)
        elif task == "inspect":
            from mglearn import explore
            return _page("ਕਾਲਮਾਂ ਦੀ ਜਾਂਚ", explore.inspect_csv(csv))
        elif task == "compare":
            import pandas as pd
            kind, rows = automl.compare(*automl.load_csv(csv, target))
            metric = "accuracy" if kind == "classification" else "R²"
            return _page("ਮਾਡਲਾਂ ਦੀ ਤੁਲਨਾ", pd.DataFrame(rows, columns=["model", metric, "spread"]))
        elif task == "fill":
            result, model, score, base = automl.fill_missing_target(csv, target)
            title = f"{model}: score {score:.2f} (baseline {base:.2f})"
            if not score > base:
                title += " · ਚੇਤਾਵਨੀ: ਇਨ੍ਹਾਂ ਮੁੱਲਾਂ 'ਤੇ ਭਰੋਸਾ ਨਾ ਕਰੋ"
            return _page(title, result.sort_values("predicted", ascending=False),
                         download="filled.csv")
        elif task == "whatif":
            return make_whatif(csv, target)
        elif task == "cluster":
            from mglearn import explore
            result, k, score = explore.cluster(csv)
            return _page(f"{k} ਗਰੁੱਪ (silhouette {score:.2f})", result, download="clusters.csv")
        elif task == "outliers":
            from mglearn import textml
            return _page("ਅਜੀਬ ਕਤਾਰਾਂ", textml.outliers(csv), download="outliers.csv")
        elif task == "forecast":
            from mglearn import forecast
            history, future, error, naive = forecast.forecast(csv, target)
            forecast.chart(history, future, out)
            with open(out, encoding="utf-8") as f:
                page = f.read()
            warning = ("<p><b>ਚੇਤਾਵਨੀ:</b> ਆਖਰੀ ਮੁੱਲ ਦੁਹਰਾਉਣ ਤੋਂ ਬਿਹਤਰ ਨਹੀਂ। ਇਸ 'ਤੇ ਭਰੋਸਾ ਨਾ ਕਰੋ।</p>"
                       if error >= naive else "")
            values = ", ".join(f"{v:.4g}" for v in future)
            return page + f"<p>test error {error:.4g} (naive {naive:.4g})</p>{warning}<p>{values}</p>"
        else:
            raise ValueError("unknown task")
        with open(out, encoding="utf-8") as f:
            return f.read()


def _page(title, table, download=None, show=200):
    """A table page; `download` adds a link that saves the whole table as CSV."""
    link = ""
    if download:
        data = quote("\ufeff" + table.to_csv(index=False))
        link = f'<p><a download="{download}" href="data:text/csv;charset=utf-8,{data}">CSV ਡਾਊਨਲੋਡ ਕਰੋ</a></p>'
    return ('<!DOCTYPE html><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            '<style>:root{color-scheme:light dark}body{font-family:system-ui;margin:16px}'
            'td,th{padding:3px 8px}div{overflow-x:auto}</style>'
            f"<h2>{html.escape(title)}</h2>{link}<div>{table.head(show).to_html(index=False)}</div>")


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, text, kind="text/html"):
        body = text.encode()
        self.send_response(code)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _local(self):
        # Rejects other host names, which blocks DNS rebinding.
        return self.headers.get("Host", "").split(":")[0] in ("127.0.0.1", "localhost")

    def do_GET(self):
        if self._local() and self.path == "/":
            self._send(200, FORM)
        else:
            self._send(404, "not found", "text/plain")

    def do_POST(self):
        # The custom header stops other web pages from posting to this server.
        if not self._local() or self.headers.get("X-ML-App") != "1":
            return self._send(403, "forbidden", "text/plain")
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= LIMIT:
                raise ValueError("CSV must be between 1 byte and 5 MB")
            query = parse_qs(urlparse(self.path).query)
            data = self.rfile.read(length)
            if urlparse(self.path).path == "/predict":
                return self._send(200, predict_one(data.decode()), "text/plain")
            self._send(200, run_task(query["task"][0], query["target"][0], data))
        except (Exception, SystemExit) as exc:
            self._send(400, str(exc), "text/plain")

    def log_message(self, *args):
        pass


def serve(port=8000):
    server = HTTPServer(("127.0.0.1", port), Handler)
    print(f"Open http://127.0.0.1:{port} in your browser. Ctrl+C stops.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
