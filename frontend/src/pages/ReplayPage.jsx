import { useEffect, useState } from "react";
import { getSamples, winCurve } from "../api.js";
import { Gauge, LineChart, ModelPicker, Stat, pct } from "../components.jsx";

export default function ReplayPage({ models }) {
  const [samples, setSamples] = useState(null);
  const [matchId, setMatchId] = useState("");
  const [modelId, setModelId] = useState(null);
  const [useCompare, setUseCompare] = useState(false);
  const [modelB, setModelB] = useState("logreg");
  const [a, setA] = useState(null);
  const [b, setB] = useState(null);
  const [err, setErr] = useState("");
  const [idx, setIdx] = useState(0);
  const [playing, setPlaying] = useState(false);

  useEffect(() => { getSamples().then((s) => { setSamples(s); setMatchId(s[0]?.match_id || ""); }).catch((e) => setErr(e.message)); }, []);
  useEffect(() => {
    if (!matchId) return;
    setErr("");
    winCurve({ match_id: matchId, model_id: modelId || undefined }).then(setA).catch((e) => { setErr(e.message); setA(null); });
    if (useCompare) winCurve({ match_id: matchId, model_id: modelB }).then(setB).catch((e) => setErr(e.message)); else setB(null);
  }, [matchId, modelId, useCompare, modelB]);

  useEffect(() => { setIdx(0); setPlaying(false); }, [matchId]);
  useEffect(() => {
    if (!playing || !a) return undefined;
    if (idx >= a.points.length - 1) { setPlaying(false); return undefined; }
    const t = setTimeout(() => setIdx((i) => i + 1), 650);
    return () => clearTimeout(t);
  }, [playing, idx, a]);
  const m = a?.match;
  const cur = a ? a.points[Math.min(idx, a.points.length - 1)] : null;
  const series = a ? [{ name: a.model.name, color: "hsl(var(--accent))", points: a.points.map((p) => ({ x: p.over, y: p.win_probability })) }] : [];
  if (b) series.push({ name: b.model.name, color: "hsl(var(--accent2))", dashed: true, points: b.points.map((p) => ({ x: p.over, y: p.win_probability })) });
  const wk = a ? a.points.filter((p, i) => i && p.wickets > a.points[i - 1].wickets).map((p) => ({ x: p.over })) : [];

  return (
    <div className="grid">
      <div className="card span2">
        <h3>Replay a real held-out match</h3>
        <p className="muted small" style={{ marginTop: 0 }}>These matches are from the test set (the most recent 20 %). The models never saw them in training. The chart shows the chasing team's win probability after every over.</p>
        <div className="fields">
          <label className="field wide"><span>Match</span>
            <select value={matchId} onChange={(e) => setMatchId(e.target.value)}>
              {(samples || []).map((s) => <option key={s.match_id} value={s.match_id}>{s.label}</option>)}
            </select>
          </label>
          <ModelPicker models={models} task="classification" modelId={modelId} setModelId={setModelId} label="Model" />
          <label className="check"><input type="checkbox" checked={useCompare} onChange={(e) => setUseCompare(e.target.checked)} /> Overlay a second model</label>
          {useCompare && models && (
            <label className="field"><span>Second model</span>
              <select value={modelB} onChange={(e) => setModelB(e.target.value)}>
                {models.models.filter((x) => x.task === "classification").map((x) => <option key={x.id} value={x.id}>{x.name}</option>)}
              </select>
            </label>
          )}
        </div>
        {err && <div className="alert" role="alert">{err}</div>}
      </div>

      {a && (
        <div className="card span2">
          <h3>{m.batting_team} chasing {m.target} · {m.venue}</h3>
          <LineChart series={series} prob xLabel="over of the chase" yLabel="win probability of the chasing team" markers={wk} cursor={cur?.over} onPick={(x) => { setPlaying(false); setIdx(a.points.findIndex((q) => q.over === x)); }} />
          {cur && (
            <div className="scrub">
              <div className="row wrap" style={{ marginBottom: 8 }}>
                <button type="button" className="primary" onClick={() => { if (idx >= a.points.length - 1) setIdx(0); setPlaying((v) => !v); }}>{playing ? "Pause" : idx >= a.points.length - 1 ? "Replay" : "Play"}</button>
                <label className="field" style={{ flex: 1, minWidth: 220 }}><span className="slider-top"><span>Move through the chase (or click the chart)</span><span className="slider-val">over {cur.over}</span></span>
                  <input type="range" min="0" max={a.points.length - 1} value={idx} onChange={(e) => { setPlaying(false); setIdx(+e.target.value); }} /></label>
              </div>
              <div className="live-grid">
                <Gauge p={cur.win_probability} caption={`chance ${m.batting_team} win`} />
                <div className="stats" style={{ borderTop: "none" }}>
                  <Stat label="Score" value={`${cur.score}/${cur.wickets}`} hint={`after ${cur.over} overs`} />
                  <Stat label="Needed" value={Math.max(m.target - cur.score, 0)} hint={`target ${m.target}`} />
                  <Stat label="Wickets in hand" value={10 - cur.wickets} />
                </div>
              </div>
            </div>
          )}
          <p className="muted small">Dotted vertical lines mark overs in which a wicket fell. Above 50 %: the chasing team ({m.batting_team}) is favoured.</p>
          <p><b>Actual result:</b> {m.result}. <b>Model at the start:</b> {pct(a.points[0].win_probability)}; <b>last point shown:</b> {pct(a.points[a.points.length - 1].win_probability)} (over {a.points[a.points.length - 1].over}).</p>
          <details><summary>Over-by-over table</summary>
            <table><thead><tr><th>Over</th><th>Score</th><th>Wickets</th><th>P(chase wins)</th></tr></thead>
              <tbody>{a.points.map((p) => <tr key={p.over}><td>{p.over}</td><td>{p.score}</td><td>{p.wickets}</td><td>{pct(p.win_probability)}</td></tr>)}</tbody></table>
          </details>
        </div>
      )}
    </div>
  );
}
