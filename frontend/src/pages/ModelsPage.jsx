import { useState } from "react";
import { MetricTable, Stat, pct } from "../components.jsx";

export default function ModelsPage({ info, models }) {
  const [task, setTask] = useState("classification");
  if (!info || !models) return <p className="muted">Loading…</p>;
  const f = info.final.classification, r = info.final.regression;
  const st = f.accuracy_by_stage || [];
  return (
    <div className="grid">
      <div className="card span2">
        <h3>Default models on the test set</h3>
        <div className="stats">
          <Stat label={`Win predictor: ${f.name}`} value={pct(f.test.Accuracy)} hint={`accuracy · F1 ${f.test.F1.toFixed(3)} · ROC-AUC ${f.test.ROC_AUC.toFixed(3)}`} />
          <Stat label={`Score predictor: ${r.name}`} value={r.test.MAE.toFixed(1)} unit=" runs" hint={`MAE · RMSE ${r.test.RMSE.toFixed(1)} · R² ${r.test.R2.toFixed(2)}`} />
          <Stat label="Beats the simple rule?" value={`+${((f.test.Accuracy - f.baselines["Rule: current rate vs required rate"].Accuracy) * 100).toFixed(1)}`} unit=" pts" hint="accuracy vs required-rate rule" />
        </div>
      </div>

      <div className="card span2">
        <h3>All selectable models (test set)</h3>
        <div className="seg" role="tablist" aria-label="Task">
          <button type="button" className={task === "classification" ? "on" : ""} onClick={() => setTask("classification")}>Win probability (classification)</button>
          <button type="button" className={task === "regression" ? "on" : ""} onClick={() => setTask("regression")}>Projected score (regression)</button>
        </div>
        <div style={{ marginTop: 16 }}><MetricTable models={models.models} task={task} /></div>
      </div>

      {st.length > 0 && (
        <div className="card">
          <h3>Accuracy by stage of the chase</h3>
          <ul className="hbars">
            {st.filter((_, i) => i % 2 === 0).map((s) => (
              <li key={s.over_mid}><span>over {s.over_mid.toFixed(1)}</span><span className="hb-track"><span className="hb-fill" style={{ width: `${s.acc * 100}%` }} /></span><span className="hb-val">{pct(s.acc, 0)}</span></li>
            ))}
          </ul>
          <p className="muted small">Early overs are close to a coin flip; the model becomes confident as the match takes shape.</p>
        </div>
      )}

      <div className="card">
        <h3>What drives the prediction</h3>
        <ul className="hbars">
          {Object.entries(info.top_features || {}).slice(0, 8).map(([k, v], _, arr) => (
            <li key={k}><span>{k}</span><span className="hb-track"><span className="hb-fill" style={{ width: `${(v / arr[0][1]) * 100}%` }} /></span><span className="hb-val">{v.toFixed(3)}</span></li>
          ))}
        </ul>
        <p className="muted small">Permutation importance on validation data: the chase arithmetic (runs, balls, wickets left) dominates.</p>
      </div>
    </div>
  );
}
