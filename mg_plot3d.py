"""Rotatable 3D charts as one offline HTML file (no libraries needed in the browser)."""
import json

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.inspection import permutation_importance
from sklearn.metrics import silhouette_score

from mglearn import automl

PAGE = r"""<!DOCTYPE html>
<html lang="pa"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>3D ML ਚਾਰਟ</title>
<style>
:root{color-scheme:dark}
body{margin:0 auto;max-width:700px;padding:10px;background:#0d1117;color:#e6edf3;font-family:system-ui,sans-serif}
canvas{width:100%;aspect-ratio:1;touch-action:none;border:1px solid #30363d;border-radius:8px}
select,button{font-size:16px;padding:8px;margin:4px 4px 4px 0}
</style></head><body>
<select id="pick" aria-label="ਚਾਰਟ"></select>
<canvas id="c" width="800" height="800"></canvas>
<div><button id="spin">⏯ ਘੁੰਮਾਓ</button><button id="in">＋</button><button id="out">－</button>
<button id="reset">ਰੀਸੈੱਟ</button><button id="save">PNG ਸੇਵ</button></div>
<p id="info"></p>
<script>
const PLOTS = __DATA__;
const $ = id => document.getElementById(id), cv = $("c"), ctx = cv.getContext("2d");
let yaw = .7, pitch = .45, zoom = 1, spinning = true, plot = PLOTS[0];
const color = (i, a = 1) => `hsla(${(210 + i * 137) % 360},75%,60%,${a})`;

function project([x, y, z]) {
  const a = x * Math.cos(yaw) - z * Math.sin(yaw), b = x * Math.sin(yaw) + z * Math.cos(yaw);
  const up = y * Math.cos(pitch) - b * Math.sin(pitch), depth = y * Math.sin(pitch) + b * Math.cos(pitch);
  const s = 160 * zoom * 4 / (4 + depth);
  return [400 + a * s, 400 - up * s, depth];
}
function path(pts) {
  ctx.beginPath();
  pts.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]));
}
function text(s, p) { ctx.fillStyle = "#e6edf3"; ctx.fillText(s, p[0], p[1]); }

function draw() {
  ctx.clearRect(0, 0, 800, 800);
  ctx.fillStyle = "#0d1117"; ctx.fillRect(0, 0, 800, 800);
  ctx.font = "22px system-ui"; ctx.textAlign = "center";
  ctx.strokeStyle = "#30363d"; ctx.lineWidth = 1;
  for (let i = -1; i <= 1; i += .5) {
    path([project([i, -1, -1]), project([i, -1, 1])]); ctx.stroke();
    path([project([-1, -1, i]), project([1, -1, i])]); ctx.stroke();
  }
  ctx.strokeStyle = "#8b949e";
  [[1, -1, -1], [-1, 1, -1], [-1, -1, 1]].forEach((end, i) => {
    path([project([-1, -1, -1]), project(end)]); ctx.stroke();
    text(plot.axes[i], project(end.map(v => v * 1.05)));
  });
  const items = [];
  if (plot.type === "scatter")
    for (const p of plot.points) {
      const q = project(p);
      items.push([q[2], () => {
        ctx.beginPath(); ctx.arc(q[0], q[1], 7 * zoom * 4 / (4 + q[2]), 0, 7);
        ctx.fillStyle = color(p[3]); ctx.fill();
      }]);
    }
  if (plot.type === "surface") {
    const g = plot.grid, n = g.length, at = (i, j) => [-1 + 2 * i / (n - 1), g[i][j], -1 + 2 * j / (n - 1)];
    for (let i = 0; i < n - 1; i++)
      for (let j = 0; j < n - 1; j++) {
        const cell = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
        const q = cell.map(project), h = (cell[0][1] + cell[2][1]) / 2;
        items.push([q.reduce((s, p) => s + p[2], 0) / 4, () => {
          path(q); ctx.closePath();
          ctx.fillStyle = `hsla(${220 - (h + 1) * 110},75%,55%,.9)`; ctx.fill();
          ctx.strokeStyle = "rgba(0,0,0,.3)"; ctx.stroke();
        }]);
      }
  }
  if (plot.type === "matrix") {
    const n = plot.grid.length, w = .7 / n, mid = i => -1 + (2 * i + 1) / n;
    plot.grid.forEach((row, i) => row.forEach((v, j) => {
      const c = [];
      for (const y of [-1, -1 + (v + 1) * .9 + .02])
        c.push([mid(i) - w, y, mid(j) - w], [mid(i) + w, y, mid(j) - w], [mid(i) + w, y, mid(j) + w], [mid(i) - w, y, mid(j) + w]);
      const q = c.map(project);
      [[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7],[4,5,6,7]].forEach(face => {
        const f = face.map(k => q[k]);
        items.push([f.reduce((s, p) => s + p[2], 0) / 4, () => {
          path(f); ctx.closePath(); ctx.fillStyle = `hsl(${220 - (v + 1) * 110},75%,55%)`; ctx.fill();
          ctx.strokeStyle = "#0d1117"; ctx.stroke();
        }]);
      });
    }));
    plot.grid.forEach((_, i) => items.push([-99, () => {
      text(i + 1, project([mid(i), -1.12, -1.15])); text(i + 1, project([-1.15, -1.12, mid(i)]));
    }]));
  }
  if (plot.type === "bars") {
    const n = plot.values.length, w = .7 / n;
    plot.values.forEach((v, i) => {
      const x = -1 + (2 * i + 1) / n, top = -1 + 2 * Math.max(v, 0);
      const c = [];
      for (const y of [-1, top]) c.push([x - w, y, -w], [x + w, y, -w], [x + w, y, w], [x - w, y, w]);
      const q = c.map(project);
      [[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7],[4,5,6,7]].forEach(face => {
        const f = face.map(k => q[k]);
        items.push([f.reduce((s, p) => s + p[2], 0) / 4, () => {
          path(f); ctx.closePath(); ctx.fillStyle = color(i, .95); ctx.fill();
          ctx.strokeStyle = "#0d1117"; ctx.stroke();
        }]);
      });
    });
  }
  items.sort((a, b) => b[0] - a[0]).forEach(it => it[1]());
  const legend = plot.type === "bars" ? plot.names.map((n, i) => `${n} ${plot.values[i].toFixed(2)}`) : plot.legend;
  if (legend) legend.forEach((s, i) => {
    ctx.fillStyle = color(i); ctx.fillRect(16, 16 + i * 30, 18, 18);
    ctx.textAlign = "left"; text(s, [42, 33 + i * 30]);
  });
}

PLOTS.forEach((p, i) => $("pick").add(new Option(p.title, i)));
$("pick").onchange = () => { plot = PLOTS[$("pick").value]; $("info").textContent = plot.note; draw(); };
$("info").textContent = plot.note;
const scale = f => { zoom = Math.min(3, Math.max(.4, zoom * f)); draw(); };
$("in").onclick = () => scale(1.2);
$("out").onclick = () => scale(1 / 1.2);
$("spin").onclick = () => spinning = !spinning;
$("reset").onclick = () => { yaw = .7; pitch = .45; zoom = 1; draw(); };
$("save").onclick = () => {
  const a = document.createElement("a"); a.download = "chart3d.png"; a.href = cv.toDataURL(); a.click();
};
const touches = new Map();
cv.onpointerdown = e => { spinning = false; cv.setPointerCapture(e.pointerId); touches.set(e.pointerId, e); };
cv.onpointerup = cv.onpointercancel = e => touches.delete(e.pointerId);
cv.onpointermove = e => {
  const old = touches.get(e.pointerId);
  if (!old) return;
  const other = [...touches].find(t => t[0] !== e.pointerId);
  const gap = p => Math.hypot(p.clientX - other[1].clientX, p.clientY - other[1].clientY);
  touches.set(e.pointerId, e);
  if (other) return scale(gap(e) / (gap(old) || 1));
  yaw += (e.clientX - old.clientX) * .01;
  pitch = Math.min(1.5, Math.max(-1.5, pitch + (e.clientY - old.clientY) * .01));
  draw();
};
(function loop() { if (spinning) { yaw += .006; draw(); } requestAnimationFrame(loop); })();
draw();
</script></body></html>
"""


def _scale(a):
    a = np.asarray(a, dtype=float)
    low, high = a.min(axis=0), a.max(axis=0)
    span = np.where(high > low, high - low, 1)
    return 2 * (a - low) / span - 1


def render(plots, out):
    data = json.dumps(plots, ensure_ascii=False).replace("<", "\\u003c")
    with open(out, "w", encoding="utf-8") as f:
        f.write(PAGE.replace("__DATA__", data))


def make_plots(X, y, cv=5, max_points=1500):
    """Build the 3D scatter, prediction surface and model comparison for a dataset."""
    X = automl._prepare(X)
    y = pd.Series(np.asarray(y))
    kind = automl.task_kind(y)
    classification = kind == "classification"
    numeric = [c for c in X.columns if pd.api.types.is_float_dtype(X[c])
               or (pd.api.types.is_numeric_dtype(X[c]) and X[c].nunique() > 1)]
    plots = []
    rows = np.random.RandomState(0).permutation(len(y))[:max_points]

    Z = automl.make_pipeline("tree", X, False).named_steps["prep"].fit_transform(X)
    if Z.shape[1] >= 2 and (classification or len(numeric) < 2):
        n = min(3, Z.shape[1])
        pts = PCA(n).fit_transform(Z)
        pts = _scale(np.c_[pts, np.zeros((len(pts), 3 - n))])
        legend = None
        if classification:
            codes, labels = pd.factorize(y, sort=True)
            legend = [str(v) for v in labels]
        else:
            codes = np.zeros(len(y), int)
        plots.append({"type": "scatter", "title": "3D ਬਿੰਦੂ (PCA)", "axes": ["PC1", "PC2", "PC3"],
                      "points": [[*map(float, pts[i]), int(codes[i])] for i in rows],
                      "legend": legend, "note": "ਉਂਗਲ ਨਾਲ ਘੁਮਾਓ, ਦੋ ਉਂਗਲਾਂ ਨਾਲ ਜ਼ੂਮ ਕਰੋ।"})
    elif not classification:
        a, b = numeric[:2]
        frame = X[[a, b]].fillna(X[[a, b]].median())
        pts = _scale(np.c_[frame[a], y, frame[b]])
        plots.append({"type": "scatter", "title": "3D ਬਿੰਦੂ", "axes": [str(a), "target", str(b)],
                      "points": [[*map(float, pts[i]), 0] for i in rows], "legend": None,
                      "note": "ਪਹਿਲੇ ਦੋ ਅੰਕੀ ਕਾਲਮ ਅਤੇ target।"})

    if Z.shape[1] >= 3 and len(np.unique(Z, axis=0)) >= 10:
        k, labels = max(((k, KMeans(k, n_init=10, random_state=0).fit_predict(Z[rows]))
                         for k in range(2, 7)),
                        key=lambda t: silhouette_score(Z[rows], t[1]))
        pts = _scale(PCA(3).fit_transform(Z[rows]))
        plots.append({"type": "scatter", "title": "3D ਕਲੱਸਟਰ (k-Means)", "axes": ["PC1", "PC2", "PC3"],
                      "points": [[*map(float, pt), int(c)] for pt, c in zip(pts, labels)],
                      "legend": [f"ਗਰੁੱਪ {i + 1}" for i in range(k)],
                      "note": "target ਵਰਤੇ ਬਿਨਾਂ ਬਣਾਏ ਗਰੁੱਪ।"})

    binary = classification and y.nunique() == 2
    if len(numeric) >= 2 and (binary or not classification):
        a, b = numeric[:2]
        model = automl.make_pipeline("forest", X[[a, b]], classification).fit(X[[a, b]], y)
        ga = np.linspace(X[a].min(), X[a].max(), 30)
        gb = np.linspace(X[b].min(), X[b].max(), 30)
        grid = pd.DataFrame({a: np.repeat(ga, 30), b: np.tile(gb, 30)})
        if classification:
            height = model.predict_proba(grid)[:, 1] * 2 - 1
            label = f"P({model.classes_[1]})"
        else:
            height = _scale(model.predict(grid))
            label = "prediction"
        plots.append({"type": "surface", "title": "3D ਅਨੁਮਾਨ ਸਤ੍ਹਾ",
                      "axes": [str(a), label, str(b)], "grid": height.reshape(30, 30).tolist(),
                      "note": "ਸਿਰਫ਼ ਇਨ੍ਹਾਂ ਦੋ ਕਾਲਮਾਂ 'ਤੇ ਸਿਖਲਾਇਆ random forest।"})

    if len(y) >= 20:
        order = np.random.RandomState(0).permutation(len(y))
        cut = len(y) * 3 // 4
        train, test = order[:cut], order[cut:]
        model = automl.make_pipeline("forest", X, classification).fit(X.iloc[train], y.iloc[train])
        imp = permutation_importance(model, X.iloc[test], y.iloc[test], n_repeats=5,
                                     random_state=0).importances_mean
        top = np.argsort(imp)[::-1][:8]
        if imp[top[0]] > 0:
            plots.append({"type": "bars", "title": "3D ਫੀਚਰ ਮਹੱਤਤਾ",
                          "axes": ["feature", "importance", ""],
                          "names": [str(X.columns[i]) for i in top],
                          "values": [float(max(imp[i], 0) / imp[top[0]]) for i in top],
                          "note": "ਸਭ ਤੋਂ ਅਹਿਮ ਕਾਲਮ = 1.00 (random forest)।"})

    table = X[numeric[:15]].copy()
    if not classification:
        table["target"] = y.to_numpy()
    table = table.loc[:, table.nunique() > 1]
    if table.shape[1] >= 3:
        names = [str(c) for c in table.columns]
        plots.append({"type": "matrix", "title": "3D correlation",
                      "axes": ["column", "correlation", "column"],
                      "grid": table.corr().fillna(0).to_numpy().tolist(),
                      "note": "ਉੱਚਾ/ਲਾਲ = ਇਕੱਠੇ ਵਧਦੇ, ਨੀਵਾਂ/ਨੀਲਾ = ਉਲਟ। ਕਾਲਮ: "
                              + ", ".join(f"{i + 1}. {n}" for i, n in enumerate(names))})

    _, scores = automl.compare(X, y, cv)
    metric = "accuracy" if classification else "R²"
    plots.append({"type": "bars", "title": "3D ਮਾਡਲ ਤੁਲਨਾ", "axes": ["model", metric, ""],
                  "names": [r[0] for r in scores], "values": [r[1] for r in scores],
                  "note": f"{metric}: ਉੱਚਾ ਬਿਹਤਰ। 0 ਤੋਂ ਘੱਟ ਸਕੋਰ ਦੀ ਉਚਾਈ ਜ਼ੀਰੋ ਦਿਖਦੀ ਹੈ।"})
    return plots
