import { Fragment, useEffect, useState } from "react";
import { getProject } from "../api.js";
import { MetricTable, pct } from "../components.jsx";

const fmt = (v) => (typeof v === "number" ? (Number.isInteger(v) ? v.toLocaleString() : Math.abs(v) >= 100 ? v.toFixed(1) : v.toFixed(3)) : typeof v === "boolean" ? (v ? "yes" : "no") : v == null ? "–" : Array.isArray(v) ? (v.length > 6 ? `${v.slice(0, 6).join(", ")} … (${v.length})` : v.join(", ")) : typeof v === "object" ? Object.entries(v).map(([k, x]) => `${k}: ${fmt(x)}`).join("; ") : String(v));
const label = (k) => String(k).replace(/_/g, " ");
const isObj = (v) => v && typeof v === "object" && !Array.isArray(v);

// Renders whatever the notebook stored: a table for list-of-rows / dict-of-rows, a key-value list otherwise.
export function AutoTable({ data, firstCol = "" }) {
  if (data == null) return null;
  let rows = null;
  if (Array.isArray(data) && data.length && isObj(data[0])) rows = data.map((r, i) => [i + 1, r]);
  else if (isObj(data) && Object.values(data).length && Object.values(data).every(isObj) && Object.values(data).every((v) => Object.values(v).every((x) => typeof x !== "object" || x === null)))
    rows = Object.entries(data);
  if (rows) {
    const cols = [...new Set(rows.flatMap(([, r]) => Object.keys(r)))].slice(0, 12);
    const named = !Array.isArray(data);
    return (
      <div style={{ overflowX: "auto" }}>
        <table>
          <thead><tr>{named && <th>{firstCol}</th>}{cols.map((c) => <th key={c}>{label(c)}</th>)}</tr></thead>
          <tbody>{rows.map(([k, r]) => <tr key={k}>{named && <td>{k}</td>}{cols.map((c) => <td key={c}>{fmt(r[c])}</td>)}</tr>)}</tbody>
        </table>
      </div>
    );
  }
  const entries = isObj(data) ? Object.entries(data) : [["value", data]];
  return (
    <dl className="kv" style={{ gridTemplateColumns: "minmax(140px, 220px) 1fr" }}>
      {entries.map(([k, v]) => <Fragment key={k}><dt>{label(k)}</dt><dd>{fmt(v)}</dd></Fragment>)}
    </dl>
  );
}

const Fig = ({ file, caption }) => (
  <figure className="fig">
    <a href={`/figures/${file}`} target="_blank" rel="noreferrer"><img src={`/figures/${file}`} alt={caption} loading="lazy" /></a>
    <figcaption>{caption}</figcaption>
  </figure>
);

function Section({ id, n, title, children }) {
  return (
    <section className="card span2" id={`sec-${id}`}>
      <h2><span className="num">{n}</span>{title}</h2>
      {children}
    </section>
  );
}

export default function ProjectPage({ info, models }) {
  const [R, setR] = useState(null);
  const [err, setErr] = useState("");
  useEffect(() => { getProject().then(setR).catch((e) => setErr(e.message)); }, []);
  if (err) return <div className="alert">{err}</div>;
  if (!R || !info || !models) return <p className="muted">Loading the notebook results…</p>;

  const f = info.final.classification, r = info.final.regression;
  const sections = [
    ["problem", "Problem"], ["data", "Dataset"], ["quality", "Data understanding"], ["eda", "EDA"], ["features", "Features"], ["split", "Split"],
    ["models", "Models & metrics"], ["cv", "Cross-validation"], ["tuning", "Tuning"], ["ens", "Ensembles"], ["explain", "Explainability"], ["errors", "Error analysis"], ["final", "Final model"], ["arch", "Architecture"],
  ];

  return (
    <div className="sections">
      <div className="toc">{sections.map(([id, t], i) => <a key={id} href={`#sec-${id}`} onClick={(e) => { e.preventDefault(); document.getElementById(`sec-${id}`)?.scrollIntoView({ behavior: "smooth" }); }}>{i + 1}. {t}</a>)}</div>

      <Section id="problem" n={1} title="Problem statement and objective">
        <p style={{ marginTop: 0 }}>T20 chases are decided ball by ball. Commentators, analysts and fans talk about "who is ahead", but a number is more useful than a feeling. This project learns, from every ball of every IPL match since 2008, <b>how likely the chasing team is to win from the current match state</b>, and <b>what the first innings will total</b>.</p>
        <AutoTable data={{
          "Task 1 (supervised classification)": "Will the chasing team win? Target = chase_win (1 / 0). Output = probability.",
          "Task 2 (supervised regression)": "What will the first innings total be? Target = final_score (runs).",
          "Classification metrics": "Accuracy, Precision, Recall, F1, ROC-AUC (+ Brier score, calibration)",
          "Regression metrics": "MSE, MAE, RMSE, R²",
          "Users": "Broadcasters, analysts, fantasy / strategy teams, students of data science",
          "Success criteria": "Beat simple rule-of-thumb baselines on unseen recent matches; probabilities that are well calibrated; fast live predictions",
        }} />
      </Section>

      <Section id="data" n={2} title="Dataset: source, size, cleaning">
        <p style={{ marginTop: 0 }}>Ball-by-ball records from <a href="https://cricsheet.org/downloads/" target="_blank" rel="noreferrer">Cricsheet</a> (open data, men's IPL). Every delivery becomes one row; a "match state" (score, wickets, balls, target, last 30 balls, teams, ground) is the input of the models.</p>
        <h4>Dataset</h4><AutoTable data={R.dataset} />
        <h4>Cleaning: rows before / after</h4><AutoTable data={R.cleaning} />
        <h4>Match states used for learning</h4><AutoTable data={R.states} />
        <p className="muted small"><b>Limitations:</b> no player identities in the features, no pitch / weather / toss; strongly dependent rows (a match gives ~120 states), so the effective sample size is the number of matches.</p>
      </Section>

      <Section id="quality" n={3} title="Data understanding and quality checks">
        <p style={{ marginTop: 0 }}>Types, missing values, duplicates and impossible values were checked before any modelling; the target balance is reported too.</p>
        <h4>Quality checks</h4><AutoTable data={R.quality} />
        <h4>Target distribution</h4><AutoTable data={R.target} />
        <h4>Outliers</h4><AutoTable data={R.outliers} />
      </Section>

      <Section id="eda" n={4} title="Exploratory data analysis">
        <Fig file="01_target_distribution.png" caption="Target distribution: how often the chasing side wins, and the spread of first-innings totals." />
        <Fig file="02_feature_distributions.png" caption="Distributions of the important numeric features." />
        <Fig file="03_feature_target.png" caption="Feature vs target: the win rate rises as the required rate falls and wickets in hand grow." />
        <Fig file="04_correlation.png" caption="Correlation heat-map of the engineered features; strongly related features were pruned in feature selection." />
        <Fig file="05_outliers.png" caption="Outlier analysis. Extreme values are real cricket (huge totals), so they were kept, not removed." />
        <Fig file="06_domain_chase_heatmap.png" caption="Domain-specific view: chase win rate by balls left and runs needed." />
        <h4>Win rate by ground (top grounds)</h4><AutoTable data={R.venue_chase_rate} firstCol="ground" />
      </Section>

      <Section id="features" n={5} title="Feature engineering and feature selection">
        <p style={{ marginTop: 0 }}>Raw inputs are only the teams, ground, score, wickets, balls and target. The pipeline derives the chase arithmetic (runs left, balls left, wickets left, required and current run rate, run-rate gap, resources left, momentum, stage of the innings). Identifier columns (match id, date) are dropped. Selection keeps features that help on validation data.</p>
        <h4>Features used</h4>
        <AutoTable data={{ "classification, numeric": info.features.classification.numeric, "classification, categorical": info.features.classification.categorical, "regression, numeric": info.features.regression.numeric, "number of classification features": R.n_features_cls }} />
        <h4>Feature selection result</h4><AutoTable data={R.feature_selection} />
        <Fig file="07_feature_selection.png" caption="Feature selection evidence: which feature groups improve validation performance." />
      </Section>

      <Section id="split" n={6} title="Train / validation / test split and leakage control">
        <p style={{ marginTop: 0 }}>The split is <b>by match and in time</b>: older matches train, the next block validates, the newest ≈20 % is the untouched test set. All preprocessing (encoders, scalers, feature builder) is fitted on training data only, inside a scikit-learn Pipeline.</p>
        <AutoTable data={R.split} />
        <h4>Why splitting by match matters</h4><AutoTable data={R.leakage_demo} />
        <Fig file="08_split.png" caption="Matches per partition over time." />
      </Section>

      <Section id="models" n={7} title="Baselines, models and evaluation metrics">
        <p style={{ marginTop: 0 }}>Baselines first, then {models.models.filter((m) => m.task === "classification").length} classifiers and {models.models.filter((m) => m.task === "regression").length} regressors (linear, tree, bagging, boosting, voting, stacking). The table shows the test-set metrics requested for the project: Accuracy, Precision, Recall, F1, ROC-AUC for classification and MSE, MAE, RMSE, R² for regression.</p>
        <h4>Baselines (validation)</h4><AutoTable data={R.baseline_val} firstCol="baseline" />
        <h4>Classification: all models, test set</h4><MetricTable models={models.models} task="classification" />
        <h4>Regression: all models, test set</h4><MetricTable models={models.models} task="regression" />
        <Fig file="09_individual_model_comparison.png" caption="Individual classifiers compared on validation data." />
        <Fig file="10_roc_pr_confusion.png" caption="ROC curve, precision-recall curve and confusion matrix of the leading models." />
        <Fig file="11_accuracy_by_over.png" caption="Accuracy by stage of the chase: close to a coin flip early, confident late." />
        <Fig file="15_all_models_comparison.png" caption="All classification models (individual, tuned, ensembles) side by side." />
        <Fig file="23_regression_comparison.png" caption="Regression models: MAE, RMSE and R² (validation) and residuals." />
        <h4>Regression results by over of the innings</h4><AutoTable data={R.reg_by_over} />
      </Section>

      <Section id="cv" n={8} title="Cross-validation">
        <p style={{ marginTop: 0 }}>5-fold cross-validation <b>grouped by match</b> (all states of a match stay in one fold). Compare the CV means with the validation and test scores to judge stability.</p>
        <AutoTable data={R.cv} firstCol="model" />
        <Fig file="12_cross_validation.png" caption="ROC-AUC across folds: boxes narrow = stable model." />
        <Fig file="13_learning_curve.png" caption="Learning curve: does the model need more data, or is it limited by the information in the features?" />
      </Section>

      <Section id="tuning" n={9} title="Hyperparameter tuning (RandomizedSearchCV)">
        <p style={{ marginTop: 0 }}>Search spaces are tuned with match-grouped cross-validation on training matches only; the best settings are then judged on the validation set, and the test set is touched once at the end.</p>
        <h4>Classification</h4><AutoTable data={R.tuning} firstCol="model" />
        <h4>Regression</h4><AutoTable data={R.reg_tuning} firstCol="model" />
        <Fig file="14_hyperparameter_tuning.png" caption="Default vs tuned: tuning gives small gains, which is typical when features dominate." />
      </Section>

      <Section id="ens" n={10} title="Ensemble learning and model diversity">
        <p style={{ marginTop: 0 }}>Random Forest and Extra Trees (bagging); AdaBoost, Gradient Boosting, XGBoost and LightGBM (boosting); Voting and Stacking. An ensemble helps only when its members make <b>different</b> mistakes, so disagreement and error correlation were measured.</p>
        <AutoTable data={R.diversity} />
        <Fig file="16_model_diversity.png" caption="Model diversity: pairwise prediction correlation and disagreement." />
      </Section>

      <Section id="explain" n={11} title="Explainability and feature importance">
        <p style={{ marginTop: 0 }}>Permutation importance, SHAP and partial dependence. Importance describes what the model uses, <b>not</b> what causes a win.</p>
        <h4>Permutation importance</h4><AutoTable data={R.permutation} />
        <Fig file="17_permutation_importance.png" caption="Permutation importance on validation data." />
        <Fig file="18_shap_summary.png" caption="SHAP summary: direction and size of each feature's effect." />
        <Fig file="19_partial_dependence.png" caption="Partial dependence: how P(win) changes with the key features." />
      </Section>

      <Section id="errors" n={12} title="Error analysis and calibration">
        <AutoTable data={R.error_analysis} />
        <Fig file="20_error_analysis.png" caption="Where the model is wrong: false positives / negatives by stage and situation." />
        <Fig file="21_calibration.png" caption="Calibration: when the model says 70 %, does the chasing team win about 70 % of the time?" />
        <h4>Calibration summary</h4><AutoTable data={R.calibration} />
      </Section>

      <Section id="final" n={13} title="Final model selection (test set, used once)">
        <p style={{ marginTop: 0 }}>Models were chosen on validation data (simplest among near-ties). Chosen classification model: <b>{f.name}</b> — accuracy {pct(f.test.Accuracy)}, F1 {f.test.F1.toFixed(3)}, ROC-AUC {f.test.ROC_AUC.toFixed(3)}. Chosen regression model: <b>{r.name}</b> — MAE {r.test.MAE.toFixed(2)} runs, RMSE {r.test.RMSE.toFixed(2)}, R² {r.test.R2.toFixed(3)}.</p>
        <Fig file="22_final_test_evaluation.png" caption="Final models on the untouched test matches." />
        <h4>Reload check of the saved pipelines (joblib)</h4><AutoTable data={R.reload} />
      </Section>

      <Section id="arch" n={14} title="System architecture">
        <Fig file="25_architecture.png" caption="Notebook (training) → joblib pipelines → FastAPI → React app → user. The API loads the saved pipelines and never retrains." />
        <p className="muted small">Endpoints: <code>GET /health</code>, <code>GET /models</code>, <code>POST /predict</code>, <code>POST /predict-score</code>, <code>POST /win-curve</code>, <code>GET /project</code>. Interactive API docs: <a href="/docs" target="_blank" rel="noreferrer">/docs</a>.</p>
      </Section>
    </div>
  );
}
