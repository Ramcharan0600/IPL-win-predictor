import { useState } from "react";
import { predictWin } from "../api.js";
import { Gauge, LineChart, ModelPicker, Slider, Stat, TeamSelect, VersusBar, pct, useAutoCall, useDefaults } from "../components.jsx";

const PRESETS = [
  { label: "Tight: 25 needed off 12 balls", s: { score: 150, wickets: 5, balls: 108, target: 175 } },
  { label: "Cruising: 40 needed, 8 in hand", s: { score: 130, wickets: 2, balls: 90, target: 171 } },
  { label: "Collapse: 7 down, 50 needed", s: { score: 110, wickets: 7, balls: 90, target: 160 } },
  { label: "Start of a 190 chase", s: { score: 0, wickets: 0, balls: 0, target: 191 } },
];
const oversOf = (b) => Math.floor(b / 6) + (b % 6) / 10;
const oversTxt = (b) => `${Math.floor(b / 6)}.${b % 6}`;

function verdict(res, d) {
  const p = res.win_probability, fav = res.favourite, pf = Math.max(p, 1 - p), tens = Math.round(pf * 10);
  const need = res.situation.runs_left, balls = res.situation.balls_left;
  if (pf < 0.58) return `Too close to call. ${d.batting_team} need ${need} from ${balls} balls and the model sees it as a coin toss.`;
  const how = pf >= 0.9 ? "all but" : pf >= 0.75 ? "comfortably" : "slightly";
  return `${fav} are ${how} ahead. From here, teams in this position win about ${tens} times in 10 (${res.confidence}). ${d.batting_team} need ${need} off ${balls} balls at ${res.situation.required_run_rate} an over.`;
}

export default function WinPage({ options, models }) {
  const [d, setD] = useDefaults(options);
  const [x, setX] = useState({ score: 120, wickets: 4, balls: 96, target: 178, last5: "" });
  const [modelId, setModelId] = useState(null);
  const [cmp, setCmp] = useState(false);
  const set = (k) => (v) => setX((o) => {
    const n = { ...o, [k]: v };
    if (k === "target") n.score = Math.min(n.score, n.target - 1);
    return n;
  });
  const ready = !!options && !!d.batting_team;
  const body = (id, score = x.score) => ({ ...d, score, wickets_down: x.wickets, overs: oversOf(x.balls), target: x.target,
    runs_last_5: x.last5 === "" ? null : +x.last5, model_id: id || undefined });
  const key = JSON.stringify([d, x, modelId]);

  const main = useAutoCall(() => predictWin(body(modelId)), [key], { enabled: ready });
  // what-if: same balls and wickets, different current score
  const lo = Math.max(0, x.score - 30), hi = Math.min(x.target - 1, x.score + 30);
  const whatif = useAutoCall(async () => {
    const xsv = []; for (let s = lo; s <= hi; s += Math.max(1, Math.round((hi - lo) / 12))) xsv.push(s); if (xsv.at(-1) !== hi) xsv.push(hi);
    const rs = await Promise.all(xsv.map((s) => predictWin(body(modelId, s))));
    return xsv.map((s, i) => ({ x: s, y: rs[i].win_probability }));
  }, [key], { enabled: ready, delay: 400 });
  const all = useAutoCall(async () => {
    const ids = models.models.filter((m) => m.task === "classification").map((m) => m.id);
    const out = await Promise.all(ids.map((id) => predictWin(body(id)).then((r) => ({ id, name: r.model.name, p: r.win_probability }))));
    return out.sort((a, b) => b.p - a.p);
  }, [key, cmp], { enabled: ready && cmp && !!models, delay: 400 });

  if (!options) return <p className="muted">Loading teams and grounds…</p>;
  const res = main.data;
  return (
    <div className="grid">
      <div className="card">
        <h3>Match situation</h3>
        <div className="row wrap" style={{ marginBottom: 12 }}>
          {PRESETS.map((p) => <button type="button" key={p.label} onClick={() => setX({ ...x, ...p.s, last5: "" })}>{p.label}</button>)}
        </div>
        <div className="fields" style={{ gridTemplateColumns: "1fr" }}>
          <Slider label="Target" value={x.target} min={60} max={260} unit=" runs" onChange={set("target")} />
          <Slider label="Score now" value={x.score} min={0} max={x.target - 1} unit=" runs" onChange={set("score")} />
          <Slider label="Wickets lost" value={x.wickets} min={0} max={9} onChange={set("wickets")} />
          <Slider label="Overs bowled" value={x.balls} min={0} max={119} format={oversTxt} hint="(14.3 = 14 overs 3 balls)" onChange={set("balls")} />
          <label className="field"><span>Runs in last 5 overs <em>optional, blank = estimated</em></span><input type="number" min="0" max="150" placeholder="auto" value={x.last5} onChange={(e) => setX({ ...x, last5: e.target.value })} /></label>
        </div>
        <details>
          <summary>Teams, ground and model</summary>
          <div className="fields" style={{ gridTemplateColumns: "1fr" }}>
            <TeamSelect label="Chasing team (batting)" teams={options.teams} value={d.batting_team || ""} onChange={(v) => setD({ ...d, batting_team: v })} />
            <TeamSelect label="Defending team (bowling)" teams={options.teams} value={d.bowling_team || ""} onChange={(v) => setD({ ...d, bowling_team: v })} />
            <label className="field"><span>Ground</span>
              <select value={d.venue || ""} onChange={(e) => setD({ ...d, venue: e.target.value })}>{options.venues.map((v) => <option key={v.value} value={v.value}>{v.label}</option>)}</select>
            </label>
            <ModelPicker models={models} task="classification" modelId={modelId} setModelId={setModelId} label="Classification model" />
          </div>
        </details>
      </div>

      <div className={`card sticky-result ${main.busy ? "busy" : ""}`}>
        <h3>Prediction{res ? ` · ${res.model.name}` : ""}</h3>
        {main.err && <div className="alert" role="alert">{main.err}</div>}
        {res && (
          <>
            <div className="live-grid">
              <Gauge p={res.win_probability} caption="chance the chasing team wins" />
              <div><VersusBar left={d.batting_team} right={d.bowling_team} p={res.win_probability} /></div>
            </div>
            <p className="verdict">{verdict(res, d)}</p>
            <div className="stats">
              <Stat label="Runs needed" value={res.situation.runs_left} />
              <Stat label="Balls left" value={res.situation.balls_left} />
              <Stat label="Wickets in hand" value={res.situation.wickets_left} />
              <Stat label="Required rate" value={res.situation.required_run_rate} unit=" / over" />
            </div>
            {res.warnings.map((w) => <div className="alert warn" key={w}>{w}</div>)}
          </>
        )}
        <p className="muted small" style={{ marginBottom: 0 }}>Updates automatically as you change the inputs.</p>
      </div>

      <div className="card span2">
        <h3>What if the score were different? (same overs and wickets)</h3>
        {whatif.data ? <LineChart series={[{ name: `P(${d.batting_team} win)`, color: "hsl(var(--accent))", points: whatif.data }]} prob xLabel="score now (runs)" yLabel="win probability" cursor={x.score} height={240} /> : <p className="muted">Calculating…</p>}
        <p className="muted small">Hover for values. The vertical line is your current score; the slope shows what each extra run is worth in this situation.</p>
      </div>

      <div className="card span2">
        <label className="check"><input type="checkbox" checked={cmp} onChange={(e) => setCmp(e.target.checked)} /> <b>Compare all classification models on this situation</b></label>
        {cmp && all.data && (
          <ul className="hbars">
            {all.data.map((c) => <li key={c.id}><span>{c.name}</span><span className="hb-track"><span className="hb-fill" style={{ width: `${c.p * 100}%` }} /></span><span className="hb-val">{pct(c.p)}</span></li>)}
          </ul>
        )}
        {cmp && <p className="muted small">Probability that {d.batting_team} win. Large disagreement between models signals an unusual situation.</p>}
      </div>
    </div>
  );
}
