import { useEffect, useRef, useState } from "react";
import { predictWin } from "../api.js";
import { Gauge, LineChart, ModelPicker, Stat, TeamSelect, VersusBar, pct, useDefaults } from "../components.jsx";

const BUTTONS = [
  { label: "0", e: { runs: 0 } }, { label: "1", e: { runs: 1 } }, { label: "2", e: { runs: 2 } }, { label: "3", e: { runs: 3 } },
  { label: "4", e: { runs: 4 } }, { label: "6", e: { runs: 6 } },
  { label: "W", e: { runs: 0, wicket: true }, cls: "wicket" }, { label: "Wd/Nb +1", e: { runs: 1, extra: true } },
];

// Realistic T20 chase ball outcomes, used by "Auto-play"
function randomEvent() {
  const r = Math.random();
  if (r < 0.03) return { runs: 1, extra: true };
  if (r < 0.07) return { runs: 0, wicket: true };
  const t = [[0.34, 0], [0.36, 1], [0.07, 2], [0.01, 3], [0.12, 4], [0.06, 6]];
  let x = (r - 0.07) / 0.93, acc = 0;
  for (const [w, runs] of t) { acc += w; if (x <= acc) return { runs }; }
  return { runs: 1 };
}

function summarise(events) {
  let score = 0, wickets = 0, balls = 0; const legal = [];
  for (const ev of events) {
    score += ev.runs; if (ev.wicket) wickets += 1;
    if (!ev.extra) { balls += 1; legal.push(ev.runs); }
  }
  const last30 = legal.slice(-30).reduce((a, b) => a + b, 0);
  return { score, wickets, balls, last30 };
}

export default function LivePage({ options, models }) {
  const [d, setD] = useDefaults(options);
  const [target, setTarget] = useState(178);
  const [modelId, setModelId] = useState(null);
  const [events, setEvents] = useState([]);
  const [start, setStart] = useState(null);          // probability before the first ball
  const [res, setRes] = useState(null);              // latest API response
  const [err, setErr] = useState("");
  const [auto, setAuto] = useState(false);
  const [calls, setCalls] = useState(0);
  const seq = useRef(0);

  const st = summarise(events);
  const won = st.score >= target, lost = !won && (st.wickets >= 10 || st.balls >= 120);
  const over = won || lost;

  const request = async (evs, isStart = false) => {
    const s = summarise(evs);
    if (s.score >= target) return { ...evs.at(-1), p: 1 };
    if (s.wickets >= 10 || s.balls >= 120) return { ...evs.at(-1), p: 0 };
    const r = await predictWin({ ...d, score: s.score, wickets_down: s.wickets, overs: Math.floor(s.balls / 6) + (s.balls % 6) / 10, target,
      runs_last_5: s.balls >= 30 ? s.last30 : null, model_id: modelId || undefined });
    setCalls((c) => c + 1);
    return { ...(isStart ? {} : evs.at(-1)), p: r.win_probability, res: r };
  };

  const reset = () => { seq.current += 1; setEvents([]); setRes(null); setStart(null); setAuto(false); setErr(""); };
  // a new setup (teams, ground, target, model) starts a new match and fetches the opening probability
  useEffect(() => {
    if (!d.batting_team) return;
    reset();
    const id = seq.current;
    predictWin({ ...d, score: 0, wickets_down: 0, overs: 0, target, model_id: modelId || undefined })
      .then((r) => { if (id === seq.current) { setStart(r.win_probability); setRes(r); setCalls((c) => c + 1); } })
      .catch((e) => setErr(e.message));
  }, [d.batting_team, d.bowling_team, d.venue, target, modelId]); // eslint-disable-line react-hooks/exhaustive-deps

  const addEvent = async (e) => {
    if (over) return;
    const next = [...events, e];
    setEvents(next);
    const id = seq.current;
    try {
      const out = await request(next);
      if (id !== seq.current) return;
      setEvents((cur) => cur.map((x, i) => (i === next.length - 1 ? { ...x, p: out.p } : x)));
      if (out.res) setRes(out.res);
    } catch (ex) { setErr(ex.message); setAuto(false); }
  };
  const undo = () => { if (!events.length) return; const next = events.slice(0, -1); setEvents(next); setAuto(false); setRes(null); if (next.length) request(next).then((o) => o.res && setRes(o.res)).catch((e) => setErr(e.message)); };

  useEffect(() => {
    if (!auto || over) { if (over) setAuto(false); return; }
    const t = setTimeout(() => addEvent(randomEvent()), 650);
    return () => clearTimeout(t);
  }); // eslint-disable-line react-hooks/exhaustive-deps

  // keyboard: 0-4 and 6 = runs, W = wicket, E = wide/no-ball, Backspace = undo, Space = auto-play
  useEffect(() => {
    const onKey = (e) => {
      if (/^(INPUT|SELECT|TEXTAREA)$/.test(e.target.tagName) || e.ctrlKey || e.metaKey || e.altKey) return;
      const k = e.key.toLowerCase();
      if ("012346".includes(k) && k.length === 1) { e.preventDefault(); addEvent({ runs: +k }); }
      else if (k === "w") addEvent({ runs: 0, wicket: true });
      else if (k === "e") addEvent({ runs: 1, extra: true });
      else if (k === "backspace") { e.preventDefault(); undo(); }
      else if (k === " ") { e.preventDefault(); setAuto((a) => !a); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });
  if (!options) return <p className="muted">Loading teams and grounds…</p>;

  let legalCount = 0;
  const points = [{ x: 0, y: start ?? 0.5 }];
  events.forEach((ev) => { if (!ev.extra) legalCount += 1; if (ev.p != null && !ev.extra) points.push({ x: legalCount / 6, y: ev.p }); });
  const p = over ? (won ? 1 : 0) : events.length ? (events.at(-1).p ?? res?.win_probability ?? start ?? 0.5) : start ?? 0.5;
  const recent = events.slice(-12);
  const lastEv = events.at(-1), prevP = events.length > 1 ? events.at(-2).p : start;
  const dp = lastEv && lastEv.p != null && prevP != null ? (lastEv.p - prevP) * 100 : 0;
  const callout = !lastEv ? null : lastEv.wicket ? "WICKET!" : lastEv.extra ? "EXTRA" : lastEv.runs === 6 ? "SIX!" : lastEv.runs === 4 ? "FOUR!" : lastEv.runs === 0 ? "DOT BALL" : `${lastEv.runs} RUN${lastEv.runs > 1 ? "S" : ""}`;
  const mood = Math.abs(dp) < 0.4 ? "barely moves the needle" : `${dp > 0 ? "lifts" : "cuts"} ${d.batting_team}'s chances by ${Math.abs(dp).toFixed(1)} points`;
  const swings = events.map((ev, i) => ({ ev, i, dp: ev.p != null ? ev.p - (i ? events[i - 1].p ?? start : start) : 0 }));
  const biggest = swings.reduce((b, s) => (Math.abs(s.dp) > Math.abs(b?.dp || 0) ? s : b), null);
  const overTxt = `${Math.floor(st.balls / 6)}.${st.balls % 6}`;

  return (
    <div className="grid">
      <div className="card span2">
        <h3>Set the scene</h3>
        <p className="muted small" style={{ marginTop: 0 }}>Pick the teams and a target, then score the chase yourself — or hit Auto-play and let it run. Every ball goes to <code>POST /predict</code> and the model answers with fresh odds.</p>
        <div className="fields">
          <TeamSelect label="Chasing team" teams={options.teams} value={d.batting_team || ""} onChange={(v) => setD({ ...d, batting_team: v })} />
          <TeamSelect label="Defending team" teams={options.teams} value={d.bowling_team || ""} onChange={(v) => setD({ ...d, bowling_team: v })} />
          <label className="field"><span>Ground</span>
            <select value={d.venue || ""} onChange={(e) => setD({ ...d, venue: e.target.value })}>{options.venues.map((v) => <option key={v.value} value={v.value}>{v.label}</option>)}</select>
          </label>
          <label className="field"><span>Target <em>runs</em></span><input type="number" min="1" max="450" value={target} onChange={(e) => setTarget(Math.max(1, +e.target.value || 1))} /></label>
          <ModelPicker models={models} task="classification" modelId={modelId} setModelId={setModelId} label="Classification model" />
        </div>
      </div>

      <div className="card span2 live">
        <div className="live-head">
          <div className="scoreboard"><b>{d.batting_team}</b> <span className="big">{st.score}/{st.wickets}</span> <span className="muted">({overTxt} ov) · target {target}</span></div>
          <span className={`pulse ${over ? "done" : ""}`}>{over ? (won ? "Chase completed" : "Chase over") : auto ? "Auto-playing" : "Live"}</span>
        </div>
        <div className="live-grid"><Gauge p={p} caption="chance the chasing team wins" /><div style={{ width: "100%" }}><VersusBar left={d.batting_team} right={d.bowling_team} p={p} />
        {over && <div className={`alert ${won ? "ok" : ""}`} role="status">{won ? `${d.batting_team} chased the target down.` : `${d.bowling_team} defended ${target}.`} Final model probability is set to the real outcome.</div>}
        <div className="stats" style={{ marginTop: 14 }}>
          <Stat label="Runs needed" value={Math.max(target - st.score, 0)} />
          <Stat label="Balls left" value={Math.max(120 - st.balls, 0)} />
          <Stat label="Wickets in hand" value={10 - st.wickets} />
          <Stat label="Required rate" value={res && !over ? res.situation.required_run_rate : "–"} unit=" / over" />
          <Stat label="Confidence" value={res && !over ? res.confidence : "–"} />
        </div></div></div>
        <div className="keypad" role="group" aria-label="Score the next ball">
          {BUTTONS.map((b) => <button key={b.label} type="button" className={b.cls || ""} disabled={over} onClick={() => addEvent(b.e)}>{b.label}</button>)}
        </div>
        <div className="row wrap" style={{ marginTop: 14 }}>
          <button type="button" className="primary" disabled={over} onClick={() => setAuto((a) => !a)}>{auto ? "Pause auto-play" : "Auto-play"}</button>
          <button type="button" onClick={undo} disabled={!events.length}>Undo</button>
          <button type="button" onClick={reset}>New match</button>
          <span className="muted small">{calls} API calls so far</span>
          <span className="muted small">Keys: <kbd className="kbd">0</kbd>–<kbd className="kbd">4</kbd> <kbd className="kbd">6</kbd> runs, <kbd className="kbd">W</kbd> wicket, <kbd className="kbd">E</kbd> wide/no-ball, <kbd className="kbd">Backspace</kbd> undo, <kbd className="kbd">Space</kbd> auto-play</span>
        </div>
        {err && <div className="alert" role="alert">{err}</div>}
        {callout && !over && lastEv.p != null && <p className="commentary"><b>{callout}</b>That {mood}, now {pct(lastEv.p, 0)}.</p>}
        {recent.length > 0 && (
          <div className="balls" aria-label="Recent balls">
            {recent.map((ev, i) => <span key={events.length - recent.length + i} className={`ball ${ev.wicket ? "w" : ev.runs >= 4 ? "b" : ""}`} title={ev.extra ? "extra" : ""}>{ev.wicket ? "W" : ev.extra ? "+1" : ev.runs}</span>)}
          </div>
        )}
      </div>

      <div className="card span2">
        <h3>Win probability of {d.batting_team} through the chase</h3>
        <LineChart series={[{ name: "P(chasing team wins)", color: "hsl(var(--accent))", points }]} prob xLabel="over of the chase" yLabel="win probability" />
        <p className="muted small">
          {biggest && Math.abs(biggest.dp) > 0.001
            ? <>Biggest single swing: ball {biggest.i + 1} ({biggest.ev.wicket ? "a wicket" : `${biggest.ev.runs} run${biggest.ev.runs === 1 ? "" : "s"}`}) moved the chasing team's chances by {(biggest.dp * 100).toFixed(1)} points. </>
            : <>Score some balls to see how each event moves the probability. </>}
          Wickets and boundaries late in the chase move it far more than the same events in the first overs.
        </p>
      </div>
    </div>
  );
}
