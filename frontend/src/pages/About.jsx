export default function About({ info }) {
  const s = info?.split, d = info?.dataset;
  return (
    <div className="grid">
      <div className="card span2">
        <h3>What this is</h3>
        <p style={{ marginTop: 0 }}>Two supervised machine-learning tasks on ball-by-ball IPL data: <b>classification</b> (will the chasing team win?) and <b>regression</b> (what will the first innings total be?). The models were trained and compared in a Jupyter notebook and saved with joblib; this app calls them through a FastAPI backend and lets you <b>choose the model</b>.</p>
        <dl className="kv" style={{ gridTemplateColumns: "160px 1fr" }}>
          <dt>Data</dt><dd>{d ? `${d.matches.toLocaleString()} men's IPL matches, ${d.deliveries.toLocaleString()} deliveries (Cricsheet, 2007/08 to 2026)` : "…"}</dd>
          <dt>Split</dt><dd>{s ? `By match and in time: ${s.train_matches} train, ${s.val_matches} validation, ${s.test_matches} test matches (the newest 20 %, ${s.test_from} to ${s.test_to})` : "…"}</dd>
          <dt>Inputs</dt><dd>teams, ground, score, wickets, overs, target and (optionally) runs in the last 5 overs</dd>
          <dt>Features</dt><dd>runs left, balls left, wickets left, required and current run rate, resources left, momentum, stage of the innings</dd>
        </dl>
      </div>
      <div className="card">
        <h3>How to read the numbers</h3>
        <ul className="tips">
          <li>A probability is a statement about many similar situations: "70 %" means the chasing team won about 7 of 10 times from comparable positions.</li>
          <li>Early in a chase nothing is decided, so even the best model stays near 50 %. That is correct behaviour, not a weakness.</li>
          <li>The 80 % score range is calibrated on validation data: about four in five innings finish inside it.</li>
        </ul>
      </div>
      <div className="card">
        <h3>Limitations</h3>
        <ul className="tips">
          <li>No player, pitch, weather or toss information: two chases at the same score look identical.</li>
          <li>Team and ground identity did <b>not</b> improve validation results, so predictions rest on the match situation; the selectors are for context.</li>
          <li>20-over, uninterrupted matches only; scoring rates drift over seasons, so the models need retraining.</li>
        </ul>
      </div>
    </div>
  );
}
