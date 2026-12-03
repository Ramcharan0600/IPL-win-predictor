import { useEffect, useRef, useState } from "react";

export function Stat({ label, value, unit, hint }) {
  return (
    <div className="stat">
      <span className="stat-label">{label}</span>
      <span className="stat-value">{value}<small>{unit}</small></span>
      {hint && <span className="stat-hint">{hint}</span>}
    </div>
  );
}

export const pct = (x, d = 1) => `${(x * 100).toFixed(d)} %`;

// One-line metric summary shown next to a model name
export function metricText(m) {
  const t = m.metrics.test;
  return m.task === "regression"
    ? `test MAE ${t.MAE.toFixed(1)} runs, R² ${t.R2.toFixed(2)}`
    : `test accuracy ${(t.Accuracy * 100).toFixed(1)} %, ROC-AUC ${t.ROC_AUC.toFixed(3)}`;
}

// Chooses one saved model of the given task (all models come from GET /models)
export function ModelPicker({ models, task, modelId, setModelId, label = "Model" }) {
  if (!models) return <p className="muted small">Loading models…</p>;
  const list = models.models.filter((m) => m.task === task);
  const current = list.find((m) => m.id === modelId) || list.find((m) => m.is_default);
  return (
    <label className="field wide">
      <span>{label}</span>
      <select value={current?.id || ""} onChange={(e) => setModelId(e.target.value)}>
        {list.map((m) => (
          <option key={m.id} value={m.id}>{m.name}{m.is_default ? "  (default)" : ""} [{m.family}]</option>
        ))}
      </select>
      {current && <em className="small">{metricText(current)} · {current.size_mb} MB</em>}
    </label>
  );
}

// Team / ground drop-downs and the shared state inputs
export function TeamSelect({ label, value, onChange, teams }) {
  return (
    <label className="field">
      <span>{label}</span>
      <select value={value} onChange={(e) => onChange(e.target.value)}>
        {teams.map((t) => <option key={t} value={t}>{t}</option>)}
      </select>
    </label>
  );
}

export function useDefaults(options) {
  const [v, setV] = useState({});
  useEffect(() => {
    if (options) setV({ batting_team: options.teams[0], bowling_team: options.teams[1], venue: options.venues[0]?.value });
  }, [options]);
  return [v, setV];
}

// Probability bar between two teams
export function VersusBar({ left, right, p }) {
  return (
    <div className="versus">
      <div className="vs-names"><b>{left}</b><b>{right}</b></div>
      <div className="vs-bar"><span style={{ width: `${p * 100}%` }} /></div>
      <div className="vs-vals"><span>{pct(p)}</span><span>{pct(1 - p)}</span></div>
    </div>
  );
}

// SVG line chart with hover read-out. series = [{name, color, points:[{x,y}], dashed}]; y in [0,1] when prob=true.
// cursor = x value to mark (e.g. a scrubber); onPick(x) is called when the user clicks the chart.
export function LineChart({ series, xLabel, yLabel, prob = false, height = 280, markers = [], cursor = null, onPick = null, xFmt = (x) => x, yFmt = null }) {
  const [hover, setHover] = useState(null);
  const W = 760, H = height, L = 46, R = 14, T = 12, B = 36;
  const xs = series.flatMap((s) => s.points.map((p) => p.x));
  const ys = series.flatMap((s) => s.points.map((p) => p.y));
  if (!xs.length) return null;
  const fy = yFmt || ((y) => (prob ? `${(y * 100).toFixed(1)} %` : y.toFixed(0)));
  const x0 = Math.min(...xs), x1 = Math.max(...xs);
  const pad = prob ? 0 : (Math.max(...ys) - Math.min(...ys)) * 0.08 || 1;
  const y0 = prob ? 0 : Math.min(...ys) - pad, y1 = prob ? 1 : Math.max(...ys) + pad;
  const sx = (x) => L + ((x - x0) / (x1 - x0 || 1)) * (W - L - R);
  const sy = (y) => T + (1 - (y - y0) / (y1 - y0 || 1)) * (H - T - B);
  const yt = prob ? [0, 0.25, 0.5, 0.75, 1] : Array.from({ length: 5 }, (_, i) => y0 + ((y1 - y0) * i) / 4);
  const nt = Math.min(10, Math.max(1, Math.floor(x1 - x0)));
  const xt = Array.from({ length: nt + 1 }, (_, i) => x0 + (i * (x1 - x0)) / nt);
  const nearest = (e) => {
    const r = e.currentTarget.getBoundingClientRect(); const vx = ((e.clientX - r.left) / r.width) * W;
    const x = x0 + ((vx - L) / (W - L - R)) * (x1 - x0); const base = series[0].points;
    return base.reduce((best, p) => (Math.abs(p.x - x) < Math.abs(best.x - x) ? p : best), base[0]).x;
  };
  const at = (s, x) => s.points.find((p) => p.x === x);
  const hx = hover;
  return (
    <div className="linechart" style={{ position: "relative" }}>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${yLabel} by ${xLabel}`} onMouseMove={(e) => setHover(nearest(e))} onMouseLeave={() => setHover(null)}
           onClick={onPick ? (e) => onPick(nearest(e)) : undefined} style={{ cursor: onPick ? "pointer" : "crosshair" }}>
        {yt.map((t) => (
          <g key={t}>
            <line x1={L} x2={W - R} y1={sy(t)} y2={sy(t)} className={prob && t === 0.5 ? "mid" : "grid-l"} />
            <text x={L - 6} y={sy(t) + 4} textAnchor="end" className="ax">{prob ? `${t * 100}%` : Math.round(t)}</text>
          </g>
        ))}
        {markers.map((m) => <line key={m.x} x1={sx(m.x)} x2={sx(m.x)} y1={T} y2={H - B} className="wk" />)}
        {series.map((s) => (
          <polyline key={s.name} fill="none" style={{ stroke: s.color }} strokeWidth={s.dashed ? 1.8 : 2.6} strokeDasharray={s.dashed ? "6 4" : undefined} points={s.points.map((p) => `${sx(p.x)},${sy(p.y)}`).join(" ")} />
        ))}
        {cursor != null && <line x1={sx(cursor)} x2={sx(cursor)} y1={T} y2={H - B} className="cursor-l" />}
        {cursor != null && series.map((s) => { const p = at(s, cursor); return p ? <circle key={s.name} cx={sx(p.x)} cy={sy(p.y)} r="5" style={{ fill: s.color }} className="dot-ring" /> : null; })}
        {hx != null && <line x1={sx(hx)} x2={sx(hx)} y1={T} y2={H - B} className="hover-l" />}
        {hx != null && series.map((s) => { const p = at(s, hx); return p ? <circle key={s.name} cx={sx(p.x)} cy={sy(p.y)} r="4" style={{ fill: s.color }} /> : null; })}
        {xt.map((t) => <text key={t} x={sx(t)} y={H - B + 16} textAnchor="middle" className="ax">{xFmt(Math.round(t * 10) / 10)}</text>)}
        <text x={(L + W - R) / 2} y={H - 4} textAnchor="middle" className="ax">{xLabel}</text>
      </svg>
      {hx != null && (
        <div className="tip" style={{ left: `${(sx(hx) / W) * 100}%`, transform: sx(hx) > W * 0.65 ? "translateX(-105%)" : "translateX(8px)" }}>
          <b>{xLabel.split(" ")[0]} {xFmt(hx)}</b>
          {series.map((s) => { const p = at(s, hx); return p ? <div key={s.name}><i className="sw" style={{ background: s.color }} />{s.name}: {fy(p.y)}</div> : null; })}
        </div>
      )}
      <div className="legend">{series.map((s) => <span key={s.name}><i className="sw" style={{ background: s.color, height: s.dashed ? 2 : 3 }} />{s.name}</span>)}</div>
    </div>
  );
}

// Slider + number box kept in sync
export function Slider({ label, value, min, max, step = 1, onChange, unit = "", hint, format }) {
  const set = (v) => { const n = Number(v); if (!Number.isNaN(n)) onChange(Math.min(max, Math.max(min, n))); };
  return (
    <label className="field slider">
      <span className="slider-top"><span>{label}{hint && <em> {hint}</em>}</span><span className="slider-val">{format ? format(value) : value}{unit}</span></span>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => set(e.target.value)} />
    </label>
  );
}

// Calls fn() (debounced) whenever deps change; ignores out-of-date answers. Returns { data, err, busy }.
export function useAutoCall(fn, deps, { delay = 220, enabled = true } = {}) {
  const [st, setSt] = useState({ data: null, err: "", busy: false });
  const seq = useRef(0);
  useEffect(() => {
    if (!enabled) return undefined;
    const id = ++seq.current;
    setSt((s) => ({ ...s, busy: true }));
    const t = setTimeout(async () => {
      try { const data = await fn(); if (id === seq.current) setSt({ data, err: "", busy: false }); }
      catch (e) { if (id === seq.current) setSt({ data: null, err: e.message, busy: false }); }
    }, delay);
    return () => clearTimeout(t);
  }, deps); // eslint-disable-line react-hooks/exhaustive-deps
  return st;
}

export function MetricTable({ models, task }) {
  const [sort, setSort] = useState(null);                 // { col, dir }
  const cols = task === "classification"
    ? [["Accuracy", 3], ["Precision", 3], ["Recall", 3], ["F1", 3], ["ROC_AUC", 3], ["Brier", 3]]
    : [["MSE", 0], ["MAE", 2], ["RMSE", 2], ["R2", 3]];
  let list = models.filter((m) => m.task === task);
  const key = task === "classification" ? "ROC_AUC" : "MAE";
  const best = list.reduce((b, m) => ((task === "classification" ? m.metrics.test[key] > b.metrics.test[key] : m.metrics.test[key] < b.metrics.test[key]) ? m : b), list[0]);
  if (sort) list = [...list].sort((a, b) => (sort.col === "name" ? a.name.localeCompare(b.name) : sort.col === "family" ? a.family.localeCompare(b.family) : a.metrics.test[sort.col] - b.metrics.test[sort.col]) * sort.dir);
  const th = (col, text) => <th key={col} className="sortable" onClick={() => setSort(sort?.col === col ? { col, dir: -sort.dir } : { col, dir: 1 })} aria-sort={sort?.col === col ? (sort.dir > 0 ? "ascending" : "descending") : "none"}>{text}{sort?.col === col ? (sort.dir > 0 ? " ▲" : " ▼") : ""}</th>;
  return (
    <div style={{ overflowX: "auto" }}>
      <table>
        <thead><tr>{th("name", "Model")}{th("family", "Family")}{cols.map(([c]) => th(c, c.replace("_", "-")))}</tr></thead>
        <tbody>
          {list.map((m) => (
            <tr key={m.id} className={m.id === best.id ? "best" : ""}>
              <td>{m.name}{m.is_default ? " (default)" : ""}</td><td>{m.family}</td>
              {cols.map(([c, d]) => <td key={c}>{m.metrics.test[c].toFixed(d)}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="muted small">Click a column header to sort. Test set: the most recent 20 % of matches, never used for training or selection. Highlighted = best by {key.replace("_", "-")}.</p>
    </div>
  );
}

// Large probability read-out (plain number)
export function Gauge({ p, caption = "chance of winning" }) {
  return <div className="prob"><b>{(Math.max(0, Math.min(1, p)) * 100).toFixed(0)}%</b><span>{caption}</span></div>;
}
