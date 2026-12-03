import { pct } from "../components.jsx";

export default function Home({ info, models, go }) {
  const f = info?.final.classification, r = info?.final.regression, d = info?.dataset, s = info?.split;
  return (
    <div className="grid">
      <div className="card span2">
        <p className="lede">Two machine-learning models, trained on {d ? `${d.deliveries.toLocaleString()} deliveries from ${d.matches.toLocaleString()} IPL matches` : "ball-by-ball IPL data"}. One answers <b>"will the chasing team win?"</b>, the other answers <b>"what will the first innings total?"</b>. Everything you see here is live model output, fetched from the API each time you change something.</p>
      </div>

      {f && (
        <div className="card span2">
          <h3>How good are they? Tested on {s ? `${s.test_matches} matches` : "unseen matches"} they never saw</h3>
          <div className="facts">
            <div className="fact">About {Math.round(f.test.Accuracy * 10)} in 10<small>chases called correctly ({pct(f.test.Accuracy)} accuracy, {f.name})</small></div>
            <div className="fact">±{r.test.MAE.toFixed(0)} runs<small>typical miss on a first-innings total ({r.name})</small></div>
            <div className="fact">{f.test.ROC_AUC.toFixed(2)} ROC-AUC<small>how well it ranks likely winners above likely losers (1.0 is perfect, 0.5 is a coin toss)</small></div>
          </div>
          <table className="left" style={{ marginTop: 18 }}>
            <thead><tr><th>Task</th><th>Final model</th><th>Metrics</th></tr></thead>
            <tbody>
              <tr><td>Win or lose (classification)</td><td>{f.name}</td><td>Accuracy {pct(f.test.Accuracy)} · Precision {f.test.Precision.toFixed(3)} · Recall {f.test.Recall.toFixed(3)} · F1 {f.test.F1.toFixed(3)} · ROC-AUC {f.test.ROC_AUC.toFixed(3)}</td></tr>
              <tr><td>Final total (regression)</td><td>{r.name}</td><td>MAE {r.test.MAE.toFixed(2)} runs · RMSE {r.test.RMSE.toFixed(2)} · MSE {r.test.MSE.toFixed(0)} · R² {r.test.R2.toFixed(3)}</td></tr>
            </tbody>
          </table>
          <p className="muted small" style={{ marginBottom: 0 }}>{models ? `${models.models.length} models were trained and compared. Every one of them can be picked on the prediction pages.` : ""}</p>
        </div>
      )}

      <div className="card">
        <h3>Under the hood</h3>
        <ol className="steps">
          <li><b>Notebook:</b> clean the data, explore it, build features, compare 21 models, tune and combine the best.</li>
          <li><b>Saved pipelines:</b> preprocessing and model packed together so nothing gets re-implemented.</li>
          <li><b>API (FastAPI):</b> loads them once and answers <code>/predict</code> in milliseconds.</li>
          <li><b>This app:</b> sends the match situation to the API and shows what comes back.</li>
        </ol>
      </div>

      <div className="card">
        <h3>Try it</h3>
        <ul className="tips">
          <li><a href="#live" onClick={() => go("live")}>Live match</a>: play a chase ball by ball and watch the odds swing.</li>
          <li><a href="#win" onClick={() => go("win")}>Win predictor</a> and <a href="#score" onClick={() => go("score")}>Score predictor</a>: ask "what if?" about any situation.</li>
          <li><a href="#models" onClick={() => go("models")}>Models</a>: see which model wins and by how much.</li>
          <li><a href="#project" onClick={() => go("project")}>Project</a>: the full story behind the numbers, with plots.</li>
        </ul>
      </div>
    </div>
  );
}
