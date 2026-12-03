import { useEffect, useState } from "react";
import { getHealth, getModelInfo, getModels, getOptions } from "./api.js";
import WinPage from "./pages/WinPage.jsx";
import ScorePage from "./pages/ScorePage.jsx";
import ReplayPage from "./pages/ReplayPage.jsx";
import ModelsPage from "./pages/ModelsPage.jsx";
import Home from "./pages/Home.jsx";
import LivePage from "./pages/LivePage.jsx";
import ProjectPage from "./pages/ProjectPage.jsx";
import DocsPage from "./pages/DocsPage.jsx";
import About from "./pages/About.jsx";

const GROUPS = [
  ["Overview", [["home", "Home", "Who wins the chase?", "A T20 chase swings on every ball. These models read the match situation and put a number on it — then you can test them yourself."]]],
  ["Predict", [
    ["live", "Live match", "Live match", "Play the chase yourself. Score each ball and watch the win chance rise and fall in real time."],
    ["win", "Win predictor", "Win predictor", "Chasing 178 and 58 short with 24 balls left? Drag the sliders and see how much hope is left."],
    ["score", "Score predictor", "Score predictor", "Midway through an innings, where will it finish? Get a projected total and the range it will most likely land in."],
    ["replay", "Replay a match", "Replay a real match", "Relive real IPL chases, over by over — matches the models never saw while learning."],
  ]],
  ["Evaluate", [
    ["models", "Models", "Model leaderboard", "Every model we trained, scored on matches it has never seen. Click a column to rank them."],
    ["project", "Project walkthrough", "How it was built", "From raw ball-by-ball data to a working predictor: what we checked, what we tried and where the models go wrong."],
    ["docs", "Documentation", "Documentation", "A guided walkthrough of the data, preprocessing, every algorithm, and exactly how a prediction is made."],
    ["about", "About", "About and limits", "What the data is, how it was split, and what these predictions cannot know."],
  ]],
];
const TABS = GROUPS.flatMap(([, items]) => items);

export default function App() {
  const initial = window.location.hash.replace("#", "");
  const [tab, setTabState] = useState(TABS.some(([id]) => id === initial) ? initial : "home");
  const setTab = (id) => { window.location.hash = id; setTabState(id); };
  const [health, setHealth] = useState(null);
  const [info, setInfo] = useState(null);
  const [models, setModels] = useState(null);
  const [options, setOptions] = useState(null);
  const [error, setError] = useState("");
  const [theme, setTheme] = useState(document.documentElement.getAttribute("data-theme") || "dark");
  const toggleTheme = () => { const t = theme === "dark" ? "light" : "dark"; document.documentElement.setAttribute("data-theme", t); localStorage.setItem("theme", t); setTheme(t); };

  useEffect(() => {
    const fail = (e) => setError(e.message);
    getHealth().then(setHealth).catch(fail);
    getModelInfo().then(setInfo).catch(fail);
    getModels().then(setModels).catch(fail);
    getOptions().then(setOptions).catch(fail);
  }, []);

  const ok = health?.status === "ok";
  const cur = TABS.find(([id]) => id === tab) || TABS[0];
  return (
    <div className="shell">
      <aside className="side">
        <h1>IPL Win Predictor</h1>
        <p className="sub">Supervised ML on ball-by-ball data</p>
        <nav aria-label="Pages">
          {GROUPS.map(([g, items]) => (
            <div className="nav-group" key={g}><span>{g}</span>
              {items.map(([id, label]) => <button key={id} className={tab === id ? "active" : ""} onClick={() => setTab(id)}>{label}</button>)}
            </div>
          ))}
        </nav>
        <div className="side-foot">
        <button className="theme-toggle" onClick={toggleTheme} aria-label="Switch colour theme">{theme === "dark" ? "Switch to light" : "Switch to dark"}</button>
        <div className={`status ${ok ? "ok" : "bad"}`} role="status"><i /> {health ? (ok ? `API online, ${health.models_available} models` : "API error") : error ? "API unreachable" : "Checking API…"}</div>
        </div>
      </aside>
      <div className="content">
        <div className="page-head"><h2>{cur[2]}</h2><p>{cur[3]}</p></div>
        {error && !info && <div className="alert">{error} Start the backend (see README) and reload.</div>}
        {tab === "home" && <Home info={info} models={models} go={setTab} />}
        {tab === "live" && <LivePage options={options} models={models} />}
        {tab === "win" && <WinPage options={options} models={models} />}
        {tab === "score" && <ScorePage options={options} models={models} />}
        {tab === "replay" && <ReplayPage models={models} />}
        {tab === "models" && <ModelsPage info={info} models={models} />}
        {tab === "project" && <ProjectPage info={info} models={models} />}
        {tab === "docs" && <DocsPage />}
        {tab === "about" && <About info={info} />}
        <footer>Teaching project. Data: Cricsheet ball-by-ball IPL records. Probabilities are model estimates, not betting advice.</footer>
      </div>
    </div>
  );
}
