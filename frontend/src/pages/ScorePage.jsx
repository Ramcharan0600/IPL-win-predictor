import { useState } from "react";
import { predictScore } from "../api.js";
import { LineChart, ModelPicker, Slider, Stat, TeamSelect, useAutoCall, useDefaults } from "../components.jsx";

const PRESETS = [
  { label: "Flying start: 60/0 after 6", s: { score: 60, wickets: 0, balls: 36 } },
  { label: "Steady: 88/2 after 10", s: { score: 88, wickets: 2, balls: 60 } },
  { label: "Slump: 50/5 after 9", s: { score: 50, wickets: 5, balls: 54 } },
  { label: "Death overs: 150/5 after 16", s: { score: 150, wickets: 5, balls: 96 } },
];
const oversOf = (b) => Math.floor(b / 6) + (b % 6) / 10;
const oversTxt = (b) => `${Math.floor(b / 6)}.${b % 6}`;

export default function ScorePage({ options, models }) {
  const [d, setD] = useDefaults(options);
  const [x, setX] = useState({ score: 88, wickets: 2, balls: 60, last5: "" });
  const [modelId, setModelId] = useState(null);
  const [cmp, setCmp] = useState(false);
  const set = (k) => (v) => setX((o) => ({ ...o, [k]: v }));
  const ready = !!options && !!d.batting_team;
  const body = (id, wickets = x.wickets) => ({ ...d, score: x.score, wickets_down: wickets, overs: oversOf(Math.max(1, x.balls)), runs_last_5: x.last5 === "" ? null : +x.last5, model_id: id || undefined });
  const key = JSON.stringify([d, x, modelId]);

  const main = useAutoCall(() => predictScore(body(modelId)), [key], { enabled: ready });
  // what-if: same score and overs, different wickets lost
  const whatif = useAutoCall(async () => {
    const ws = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
    const rs = await Promise.all(ws.map((w) => predictScore(body(modelId, w))));
    return ws.map((w, i) => ({ x: w, y: rs[i].projected_score }));
  }, [key], { enabled: ready, delay: 400 });
  const all = useAutoCall(async () => {
    const ids = models.models.filter((m) => m.task === "regression").map((m) => m.id);
    return (await Promise.all(ids.map((id) => predictScore(body(id)).then((r) => ({ id, name: r.model.name, s: r.projected_score }))))).sort((a, b) => b.s - a.s);
  }, [key, cmp], { enabled: ready && cmp && !!models, delay: 400 });

  if (!options) return <p className="muted">Loading teams and grounds…</p>;
  const res = main.data;
  const lo = res?.interval.low, hi = res?.interval.high;
  const base = res ? Math.max(0, Math.min(lo, res.run_rate_projection) - 15) : 0;
  const span = res ? Math.max(hi, res.run_rate_projection) + 15 - base : 1;
  const pos = (v) => `${((v - base) / span) * 100}%`;

  return (
    <div className="grid">
      <div className="card">
        <h3>Innings situation</h3>
        <div className="row wrap" style={{ marginBottom: 12 }}>
          {PRESETS.map((p) => <button type="button" key={p.label} onClick={() => setX({ ...x, ...p.s, last5: "" })}>{p.label}</button>)}
        </div>
        <div className="fields" style={{ gridTemplateColumns: "1fr" }}>
          <Slider label="Score now" value={x.score} min={0} max={260} unit=" runs" onChange={set("score")} />
          <Slider label="Wickets lost" value={x.wickets} min={0} max={9} onChange={set("wickets")} />
          <Slider label="Overs bowled" value={x.balls} min={1} max={119} format={oversTxt} hint="(14.3 = 14 overs 3 balls)" onChange={set("balls")} />
          <label className="field"><span>Runs in last 5 overs <em>optional, blank = estimated</em></span><input type="number" min="0" max="150" placeholder="auto" value={x.last5} onChange={(e) => setX({ ...x, last5: e.target.value })} /></label>
        </div>
        <details>
          <summary>Teams, ground and model</summary>
          <div className="fields" style={{ gridTemplateColumns: "1fr" }}>
            <TeamSelect label="Batting team" teams={options.teams} value={d.batting_team || ""} onChange={(v) => setD({ ...d, batting_team: v })} />
            <TeamSelect label="Bowling team" teams={options.teams} value={d.bowling_team || ""} onChange={(v) => setD({ ...d, bowling_team: v })} />
            <label className="field"><span>Ground</span>
              <select value={d.venue || ""} onChange={(e) => setD({ ...d, venue: e.target.value })}>{options.venues.map((v) => <option key={v.value} value={v.value}>{v.label}</option>)}</select>
            </label>
            <ModelPicker models={models} task="regression" modelId={modelId} setModelId={setModelId} label="Regression model" />
          </div>
        </details>
      </div>

      <div className={`card sticky-result ${main.busy ? "busy" : ""}`}>
        <h3>Projection{res ? ` · ${res.model.name}` : ""}</h3>
        {main.err && <div className="alert" role="alert">{main.err}</div>}
        {res && (
          <>
            <div className="big">{res.projected_score} <small>projected total · 80 % range {lo}–{hi}</small></div>
            <p className="verdict">Expect around <b>{res.projected_score}</b>, most likely between <b>{lo}</b> and <b>{hi}</b>. Simply keeping the current run rate would give {res.run_rate_projection}{res.projected_score > res.run_rate_projection + 3 ? ", so the model expects them to accelerate" : res.projected_score < res.run_rate_projection - 3 ? ", so the model expects them to slow down" : ""}.</p>
            <div className="range"><div className="range-bar">
              <span style={{ left: pos(lo), width: `${((hi - lo) / span) * 100}%` }} />
              <b style={{ left: pos(res.projected_score) }} title="model projection" />
            </div>
              <div className="range-labels"><span>{Math.round(base)}</span><span>simple run-rate projection: {res.run_rate_projection}</span><span>{Math.round(base + span)}</span></div>
            </div>
            <div className="stats">
              <Stat label="Still to come" value={res.runs_to_come} unit=" runs" />
              <Stat label="Balls left" value={res.situation.balls_left} />
              <Stat label="Wickets in hand" value={res.situation.wickets_left} />
              <Stat label="Current rate" value={res.situation.current_run_rate} unit=" / over" />
            </div>
            {res.warnings.map((w) => <div className="alert warn" key={w}>{w}</div>)}
          </>
        )}
        <p className="muted small" style={{ marginBottom: 0 }}>Updates automatically as you change the inputs.</p>
      </div>

      <div className="card span2">
        <h3>What if they had lost a different number of wickets? (same score and overs)</h3>
        {whatif.data ? <LineChart series={[{ name: "Projected total", color: "hsl(var(--accent))", points: whatif.data }]} xLabel="wickets lost" yLabel="projected total (runs)" cursor={x.wickets} height={240} /> : <p className="muted">Calculating…</p>}
        <p className="muted small">Hover for values. The line drops as wickets fall: the model has learned that wickets in hand are worth runs at the end of the innings.</p>
      </div>

      <div className="card span2">
        <label className="check"><input type="checkbox" checked={cmp} onChange={(e) => setCmp(e.target.checked)} /> <b>Compare all regression models on this situation</b></label>
        {cmp && all.data && (
          <ul className="hbars">
            {all.data.map((c) => <li key={c.id}><span>{c.name}</span><span className="hb-track"><span className="hb-fill" style={{ width: `${Math.min(100, (c.s / 260) * 100)}%` }} /></span><span className="hb-val">{c.s}</span></li>)}
          </ul>
        )}
      </div>
    </div>
  );
}
