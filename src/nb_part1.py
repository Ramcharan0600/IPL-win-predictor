from nbhelp import md, code

md(r"""
# 1. Project Title and Objective
# IPL Live Win Predictor
### Ball-by-ball win probability and projected score for Indian Premier League matches, with classification and regression models and ensemble learning
*CSE305 Machine Learning Fundamentals, Continuous Assessment 4 (Final Project)*

**Learning type: supervised learning**, two tasks on the same ball-by-ball data:

| Task | Question answered | Target | Metrics |
|---|---|---|---|
| **Classification (main)** | *While the second team is chasing, what is the probability that it wins?* | `chase_win` (1 = chasing team wins) | Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Brier score, confusion matrix |
| **Regression** | *While the first team is batting, what will its final score be?* | `final_score` (runs) | MSE, MAE, RMSE, R² |

**Objective.** Convert a live match situation (teams, ground, score, wickets, overs, target) into a calibrated win probability and a projected score, and expose the trained models through an API and a web app in which the user can **choose the model**.
The notebook is the development layer: it trains and compares many algorithms and exports every selectable model as a complete `joblib` pipeline (feature engineering + encoding + scaling + model); the backend and frontend only load and use them.
""")

md(r"""
# 2. Problem Statement
In a T20 chase the situation changes with every ball. Commentators, broadcasters, analysts and fans constantly ask *"how likely is the chasing team to win from here?"*, and captains face decisions (attack or consolidate, which bowler to keep for the death overs) that depend on the answer.
Simple rules of thumb (the required run rate versus the current run rate) ignore wickets in hand, the ground, the teams and the momentum of the last few overs. A learned model can combine all of them.

* **Classification task:** supervised **binary classification**; target `chase_win`; input = the match state after each legal ball of the second innings.
* **Regression task:** supervised **regression**; target `final_score`; input = the match state after each legal ball of the first innings.
* **Users / stakeholders:** cricket fans and fantasy players (live win probability), broadcasters and analysts (win-probability graphics, post-match review), team analysts and coaches (decision support, understanding which situations are really "lost").
* **Success criteria:** beat naive baselines clearly (always predicting the more common outcome; the required-rate rule for classification, the current-run-rate projection for regression), generalise to **later matches that were never seen** (time-ordered 80 / 20 split), report **well-calibrated** probabilities
  (a "70 %" prediction should win about 70 % of the time), and show how accuracy improves as the innings progresses.
* **Why plain accuracy is not enough:** at the first ball of a chase the outcome is close to a coin flip, so *no model can be highly accurate there*, whereas at 19 overs it is easy. Metrics are therefore also reported **by stage of the chase**, not only as one average over all balls.
""")

md(r"""
# 3. Dataset Source and Description
* **Dataset:** ball-by-ball data of all **men's Indian Premier League matches** from **Cricsheet** (<https://cricsheet.org/>, file `ipl_male_csv2.zip`, 6.9 MB, free open data, attribution required), format version 2.4.0.
  It contains one CSV per match with a row for every delivery, plus a `_info` file per match (teams, venue, date, toss, winner, result type, target).
* **Scope:** 1,243 matches from the 2007/08 season to 2026. About 300,000 deliveries.
* **Fields (ball-by-ball):** `match_id`, `season`, `start_date`, `venue`, `innings`, `ball` (over.ball), `batting_team`, `bowling_team`, `striker`, `non_striker`, `bowler`, `runs_off_bat`, `extras` (+ wides, noballs, byes, legbyes, penalty), `wicket_type`, `player_dismissed` and fielders.
  **Fields (match info):** date, season, venue, city, teams, toss, `winner`, `outcome` (tie / no result), `method` (D/L), `target_runs`, `target_overs`.
* **Feature types:** the raw data are identifiers, categories (teams, venue, dismissal type), dates and run counts. All model inputs are **derived** (section 10): numeric (score, wickets, balls, rates, ratios), categorical (teams, ground, stage of the innings).
* **Why it is suitable:** real, complete, public, ball-level data of a well-known league; enough observations (about 100,000 chase states and 140,000 first-innings states); the target is observed for every match; and domain knowledge (the chase arithmetic) tells us which features should matter.
* **Limitations:** every observation is **not independent** (the 120 states of a match share one outcome), so splits must be made **by match**; teams change players and names between seasons; T20 scoring rates rise over time (drift); rain-affected (D/L), tied and no-result matches have no clean label; the data holds no player quality, pitch or weather information.
""")

md("# 4. Import Libraries")
code(r"""
import os, sys, io, csv, json, time, zipfile, warnings, platform, re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib, sklearn
from IPython.display import display, Markdown
warnings.filterwarnings("ignore")

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import GroupKFold, KFold, cross_validate, RandomizedSearchCV, GridSearchCV, learning_curve
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, RidgeCV
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier, AdaBoostClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier,
                              RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor, VotingRegressor, StackingRegressor)
from sklearn.inspection import permutation_importance
from sklearn.calibration import calibration_curve
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix, ConfusionMatrixDisplay,
                             roc_curve, precision_recall_curve, brier_score_loss, log_loss, mean_absolute_error, mean_squared_error, r2_score)
from xgboost import XGBClassifier, XGBRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
import shap

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
ROOT = Path.cwd().resolve().parent if Path.cwd().name == "notebooks" else Path.cwd().resolve()
for d in ["dataset", "models/classification", "models/regression", "reports/figures", "backend"]:
    (ROOT / d).mkdir(parents=True, exist_ok=True)
FIG = ROOT / "reports" / "figures"
sys.path.insert(0, str(ROOT / "backend"))
os.environ["PYTHONPATH"] = str(ROOT / "backend") + os.pathsep + os.environ.get("PYTHONPATH", "")   # for parallel workers
from cricket_features import ChaseFeatureBuilder, InningsFeatureBuilder, canon_team, canon_venue, phase_of, CAT_COLS, BALLS

C = dict(blue="#257de0", orange="#f47230", aqua="#00b894", violet="#6a4ce2", yellow="#f2a600", magenta="#ee7fac", green="#008a17", red="#ec4647", gray="#8a8a8a")
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 100, "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 12, "grid.alpha": 0.35})
FIGURES = []
def finish(name, title=None):
    if title:
        plt.suptitle(title, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(FIG / f"{name}.png", dpi=130, bbox_inches="tight")
    FIGURES.append(name)
    plt.show()
def say(text):
    display(Markdown(text))
R = {}   # every number the report needs is stored here and written to reports/results.json
print("python", platform.python_version(), "| scikit-learn", sklearn.__version__, "| project root:", ROOT.name)
""")

md("# 5. Load Dataset")
code(r"""
zf = zipfile.ZipFile(ROOT / "dataset" / "raw" / "ipl_male_csv2.zip")
names = zf.namelist()
info_files = sorted(n for n in names if n.endswith("_info.csv"))
ball_files = sorted(n for n in names if n.endswith(".csv") and not n.endswith("_info.csv") and n != "all_matches.csv")
print(len(ball_files), "ball-by-ball files,", len(info_files), "match-info files")

def read_info(name):
    d = {"teams": []}
    for row in csv.reader(io.StringIO(zf.read(name).decode("utf-8"))):
        if row[0] != "info" or len(row) < 3: continue
        k, v = row[1], row[2]
        if k == "team": d["teams"].append(v)
        elif k in ("target_runs", "target_overs"): d[k] = row[3] if len(row) > 3 else v      # format: info,target_runs,<innings>,<value>
        elif k not in ("player", "umpire", "reserve_umpire", "tv_umpire", "registry", "match_referee", "player_of_match", "event", "gender", "team_type", "balls_per_over", "match_type", "overs"):
            d.setdefault(k, v)
    return d
matches = pd.DataFrame([read_info(n) for n in info_files])
matches["match_id"] = matches["match_id"].astype(int)
balls = pd.concat([pd.read_csv(zf.open(n), low_memory=False) for n in ball_files], ignore_index=True)
print("ball-by-ball rows:", f"{len(balls):,}", "| matches:", len(matches))
display(balls.head(4).iloc[:, :14])
display(matches.head(3))
R["dataset"] = dict(source="Cricsheet ipl_male_csv2 (v2.4.0)", matches=int(len(matches)), deliveries=int(len(balls)), ball_columns=int(balls.shape[1]))
""")

md("# 6. Dataset Inspection")
code(r"""
display(balls.dtypes.to_frame("dtype").T.iloc[:, :14])
display(balls[["runs_off_bat", "extras", "innings"]].describe().round(2))
print("innings values:", balls.innings.value_counts().sort_index().to_dict(), "(3 and 4 are super overs)")
print("dismissal types:", balls.wicket_type.value_counts().to_dict())
print("seasons:", sorted(matches.season.unique()))
print("distinct venue strings:", balls.venue.nunique(), "-> after canonicalisation:", balls.venue.map(canon_venue).nunique())
print("distinct team strings:", balls.batting_team.nunique(), "-> after canonicalisation:", balls.batting_team.map(canon_team).nunique())
""")

md("# 7. Data-Quality Checks")
code(r"""
d = matches.copy()
q = {"matches": len(d),
     "matches without a winner": int(d.winner.isna().sum()),
     "outcome = tie": int((d.get("outcome") == "tie").sum()),
     "outcome = no result": int((d.get("outcome") == "no result").sum()),
     "Duckworth-Lewis (rain) matches": int(d.method.notna().sum()),
     "matches with a reduced chase (target_overs != 20)": int((pd.to_numeric(d.target_overs, errors="coerce") != 20).sum()),
     "deliveries with missing batting team": int(balls.batting_team.isna().sum()),
     "deliveries with missing runs_off_bat": int(balls.runs_off_bat.isna().sum()),
     "fully duplicated delivery rows": int(balls.duplicated(["match_id", "innings", "ball", "striker", "bowler", "runs_off_bat", "extras"]).sum()),
     "venue spelling variants merged": int(balls.venue.nunique() - balls.venue.map(canon_venue).nunique()),
     "team name variants merged": int(balls.batting_team.nunique() - balls.batting_team.map(canon_team).nunique())}
display(pd.Series(q, name="count").to_frame())
R["quality"] = q
""")
md(r"""
**Findings.** Ball and match records are complete (no missing teams or runs). The real-world defects are at **match level**: some matches have **no result**, some ended in a **tie** (decided by a super over), and some were **rain-affected (Duckworth-Lewis)** with a revised target or a shortened chase;
none of these has a clean "did the chasing team win a standard 20-over chase" label. Names are also inconsistent over time: franchises were renamed (Delhi Daredevils → Delhi Capitals, Kings XI Punjab → Punjab Kings, Royal Challengers Bangalore → Bengaluru) and ground names appear with several spellings,
which would split one category into several and hide the signal.
""")

md("# 8. Data Cleaning")
code(r"""
n0, b0 = len(matches), len(balls)
steps = {}
ok = matches.copy()
ok = ok[ok.winner.notna()];                                                    steps["matches without a winner / no result"] = n0 - len(ok)
n = len(ok); ok = ok[ok.get("outcome").isna()];                                steps["tied matches (decided by a super over)"] = n - len(ok)
n = len(ok); ok = ok[ok.method.isna()];                                        steps["rain-affected (Duckworth-Lewis) matches"] = n - len(ok)
n = len(ok); ok = ok[pd.to_numeric(ok.target_overs, errors="coerce") == 20];   steps["shortened chases (target_overs != 20)"] = n - len(ok)
display(pd.Series(steps, name="matches removed").to_frame())
clean_ids = set(ok.match_id)
bb = balls[balls.match_id.isin(clean_ids) & balls.innings.isin([1, 2])].copy()      # super-over innings (3, 4) are not part of the 20-over contest
bb["batting_team"] = bb.batting_team.map(canon_team); bb["bowling_team"] = bb.bowling_team.map(canon_team)
ok["winner"] = ok.winner.map(canon_team)
print(f"matches before: {n0:,} | after: {len(ok):,} | deliveries before: {b0:,} | after (innings 1-2 of clean matches): {len(bb):,}")
R["cleaning"] = dict(matches_before=int(n0), matches_after=int(len(ok)), deliveries_before=int(b0), deliveries_after=int(len(bb)), steps={k: int(v) for k, v in steps.items()})
""")
code(r"""
# turn deliveries into MATCH STATES: one row after every legal delivery (wides and no-balls do not count as balls)
bb = bb.sort_values(["match_id", "innings"], kind="stable").reset_index(drop=True)
bb["runs"] = bb.runs_off_bat.fillna(0) + bb.extras.fillna(0)
bb["legal"] = bb.wides.isna() & bb.noballs.isna()
bb["is_wicket"] = bb.player_dismissed.notna() & ~bb.wicket_type.isin(["retired hurt", "retired not out"])
g = bb.groupby(["match_id", "innings"], sort=False)
bb["score"] = g.runs.cumsum(); bb["wickets_down"] = g.is_wicket.cumsum(); bb["balls_bowled"] = g.legal.cumsum()
total = g.runs.sum().rename("innings_total").reset_index()
st = bb[bb.legal].copy()
st["score_30_ago"] = st.groupby(["match_id", "innings"], sort=False).score.shift(30).fillna(0)
st["runs_last_5"] = st.score - st.score_30_ago
start = (st.groupby(["match_id", "innings"], sort=False).first().reset_index().assign(score=0, wickets_down=0, balls_bowled=0, runs_last_5=0))
st = pd.concat([start, st], ignore_index=True).drop_duplicates(["match_id", "innings", "balls_bowled"], keep="last")
st = st.merge(total, on=["match_id", "innings"]).merge(ok[["match_id", "date", "season", "winner"]].rename(columns={"season": "season_info"}), on="match_id")
st["date"] = pd.to_datetime(st["date"].str.replace("/", "-"))
st = st.sort_values(["date", "match_id", "innings", "balls_bowled"]).reset_index(drop=True)
keep = ["match_id", "date", "innings", "batting_team", "bowling_team", "venue", "score", "wickets_down", "balls_bowled", "runs_last_5", "innings_total", "winner"]
st = st[keep]

# 2nd innings (chase): target = first-innings total + 1, label = did the chasing team win?
t1 = st[st.innings == 1].groupby("match_id").innings_total.first().rename("first_total")
chase = st[st.innings == 2].merge(t1, on="match_id")
chase["target"] = chase.first_total + 1
chase["chase_win"] = (chase.winner == chase.batting_team).astype(int)
chase = chase[(chase.score < chase.target) & (chase.wickets_down < 10) & (chase.balls_bowled < BALLS)].reset_index(drop=True)     # outcome still open
inn1 = st[(st.innings == 1) & (st.wickets_down < 10) & (st.balls_bowled < BALLS)].rename(columns={"innings_total": "final_score"}).reset_index(drop=True)
inn1 = inn1[inn1.balls_bowled >= 1]
print(f"chase states: {len(chase):,} from {chase.match_id.nunique()} matches | first-innings states: {len(inn1):,} from {inn1.match_id.nunique()} matches")
display(chase.head(3)); display(inn1.head(3))
R["states"] = dict(chase_rows=int(len(chase)), chase_matches=int(chase.match_id.nunique()), inn1_rows=int(len(inn1)), inn1_matches=int(inn1.match_id.nunique()))
""")
md(r"""
**Interpretation.** One row now describes *the situation after one legal delivery*: who is batting, the ground, score, wickets, balls bowled, runs in the last 30 balls, and, for the chase, the target; the label is the final result of that match.
Rows are **not independent** (every row of a match carries the same label or final score), so all splitting and cross-validation below is done **by match**. The chase table stops as soon as the result is decided (target reached, all out or 20 overs).
""")

md("# 9. Exploratory Data Analysis")
md("### 9.1 Target distribution")
code(r"""
mw = chase.groupby("match_id").chase_win.first()
fig, ax = plt.subplots(1, 3, figsize=(16, 3.9))
ax[0].bar(["defending team wins", "chasing team wins"], [(mw == 0).sum(), (mw == 1).sum()], color=[C["blue"], C["orange"]]); ax[0].set(title="Matches: who wins?", ylabel="matches")
for i, v in enumerate([(mw == 0).sum(), (mw == 1).sum()]): ax[0].text(i, v, f"{v} ({v/len(mw)*100:.1f} %)", ha="center", va="bottom")
vc = chase.chase_win.value_counts().sort_index()
ax[1].bar(["state: lose", "state: win"], vc.values, color=[C["blue"], C["orange"]]); ax[1].set(title="Chase states (rows) by label", ylabel="rows")
ax[2].hist(inn1.groupby("match_id").final_score.first(), bins=30, color=C["aqua"], edgecolor="white"); ax[2].set(title="Regression target: first-innings total", xlabel="runs", ylabel="matches")
finish("01_target_distribution")
R["target"] = dict(chase_win_share_matches=float(mw.mean()), chase_win_share_rows=float(chase.chase_win.mean()), final_score_mean=float(inn1.groupby("match_id").final_score.first().mean()),
                   final_score_std=float(inn1.groupby("match_id").final_score.first().std()))
say(f"**Interpretation.** The chasing team won {mw.mean()*100:.1f} % of the {len(mw)} matches, so the classes are close to balanced (imbalance ratio {max(mw.mean(),1-mw.mean())/min(mw.mean(),1-mw.mean()):.2f}); "
    f"accuracy is meaningful, but PR-AUC, recall and F1 are reported as well. First-innings totals average {R['target']['final_score_mean']:.0f} runs (SD {R['target']['final_score_std']:.0f}), roughly bell-shaped, which is why a constant "
    f"prediction has an R² of 0 and a regression model has to explain the spread.")
""")

md("### 9.2 Important feature distributions")
code(r"""
CH = ChaseFeatureBuilder().fit(chase).transform(chase); CH["chase_win"] = chase.chase_win.values; CH["match_id"] = chase.match_id.values
fig, ax = plt.subplots(2, 3, figsize=(16, 7.5))
for a, c, up in zip(ax.ravel(), ["runs_left", "balls_left", "wickets_left", "rrr", "crr", "target"], [250, 120, 10, 20, 15, 260]):
    for lab, nm in ((0, "chase loses"), (1, "chase wins")):
        a.hist(CH.loc[CH.chase_win == lab, c].clip(upper=up), bins=40, alpha=.5, density=True, label=nm, color=[C["blue"], C["orange"]][lab])
    a.set(title=c, ylabel="density"); a.legend(fontsize=8)
finish("02_feature_distributions", "Distribution of the main chase features by outcome")
say("**Interpretation.** Winning chases have far fewer runs left and a lower required run rate; losing chases pile up at large `runs_left`, high `rrr` and few wickets in hand. `balls_left` and `target` overlap strongly between the classes, "
    "i.e. they matter only **in combination** with the other variables, one reason tree ensembles are expected to beat a purely linear model.")
""")

md("### 9.3 Feature-target relationships")
code(r"""
fig, ax = plt.subplots(1, 3, figsize=(17, 4.4))
CH["rrr_bin"] = pd.cut(CH.rrr, [0, 4, 6, 8, 9, 10, 12, 14, 18, 40])
CH.groupby("rrr_bin").chase_win.mean().plot(kind="bar", ax=ax[0], color=C["orange"]); ax[0].set(title="Win rate by required run rate", xlabel="required run rate (runs per over)", ylabel="share of states won"); ax[0].tick_params(axis="x", rotation=40)
CH.groupby("wickets_left").chase_win.mean().plot(kind="bar", ax=ax[1], color=C["violet"]); ax[1].set(title="Win rate by wickets in hand", xlabel="wickets left", ylabel="share of states won")
CH["over"] = (CH.balls_bowled // 6) + 1
CH.groupby("over").chase_win.mean().plot(ax=ax[2], marker="o", color=C["aqua"]); ax[2].set(title="Win rate by over of the chase", xlabel="over", ylabel="share of states won", ylim=(0, 1))
finish("03_feature_target")
say("**Interpretation.** The win rate falls steadily with the required run rate (from about nine in ten when under 4 an over to almost none above 14) and rises with wickets in hand, a dose-response pattern that matches cricket logic. "
    "The win rate by over stays near the overall level, because averaging all states of all matches hides the signal: **it is the combination of runs, balls and wickets, not the over itself, that decides**.")
""")

md("### 9.4 Correlation analysis")
code(r"""
num_cols = ChaseFeatureBuilder.NUM
corr = CH[num_cols + ["chase_win"]].corr()
fig, ax = plt.subplots(figsize=(11, 8.5))
sns.heatmap(corr, cmap="vlag", center=0, annot=True, fmt=".2f", annot_kws={"size": 7}, linewidths=.3, ax=ax, cbar_kws={"label": "Pearson r"})
ax.set_title("Correlation of the engineered chase features and the label")
finish("04_correlation")
lc = corr["chase_win"].drop("chase_win").sort_values(key=abs, ascending=False)
pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(num_cols) for b in num_cols[i + 1:] if abs(corr.loc[a, b]) > 0.9]
R["eda_corr"] = dict(label_corr=lc.round(3).to_dict(), collinear_pairs=[(a, b, round(float(r), 3)) for a, b, r in pairs])
say(f"**Interpretation.** The strongest linear links with winning are `{lc.index[0]}` (r = {lc.iloc[0]:+.2f}), `{lc.index[1]}` ({lc.iloc[1]:+.2f}) and `{lc.index[2]}` ({lc.iloc[2]:+.2f}). "
    f"Several features are near-duplicates (|r| > 0.9): {', '.join(f'{a}/{b}' for a, b, _ in pairs[:6])}{' ...' if len(pairs) > 6 else ''}; they carry the same information in different units, which can hurt linear models (instability) but not trees.")
""")

md("### 9.5 Outlier analysis")
code(r"""
tot = inn1.groupby("match_id").final_score.first(); dts = inn1.groupby("match_id").date.first()
fig, ax = plt.subplots(1, 3, figsize=(17, 4.2))
sns.boxplot(x=tot, ax=ax[0], color=C["aqua"]); ax[0].set(title="First-innings totals", xlabel="runs")
sns.boxplot(x=CH.rrr.clip(upper=40), ax=ax[1], color=C["orange"]); ax[1].set(title="Required run rate (capped at 36)", xlabel="runs per over")
sns.boxplot(x=dts.dt.year, y=tot, ax=ax[2], color=C["violet"], showfliers=True); ax[2].set(title="First-innings total by year (scoring drift)", xlabel="year", ylabel="runs"); ax[2].tick_params(axis="x", rotation=60)
finish("05_outliers")
iqr = tot.quantile(.75) - tot.quantile(.25); n_out = int(((tot < tot.quantile(.25) - 1.5 * iqr) | (tot > tot.quantile(.75) + 1.5 * iqr)).sum())
yr = tot.groupby(dts.dt.year).mean()
R["outliers"] = dict(inn1_total_outliers=n_out, min=int(tot.min()), max=int(tot.max()), mean_by_year=yr.round(1).to_dict(), rrr_share_capped=float((CH.rrr >= 36).mean()))
say(f"**Interpretation.** {n_out} first-innings totals are statistical outliers (range {tot.min():.0f} to {tot.max():.0f}); they are real matches (collapses and record totals), so they are **kept**. "
    f"The required run rate is capped at 36 (six runs off every ball), which affects {R['outliers']['rrr_share_capped']*100:.2f} % of states. The yearly boxplot shows **drift**: the average first-innings score moved from about {yr.iloc[0]:.0f} runs ({yr.index[0]}) to {yr.iloc[-1]:.0f} runs ({yr.index[-1]}). "
    "A model trained on old seasons will under-predict new ones, which is why the evaluation split is chronological and why monitoring for drift is part of the project's limitations.")
""")

md("### 9.6 Domain-specific visualisation: the chase heat-map")
code(r"""
CH["runs_left_bin"] = pd.cut(CH.runs_left, list(range(0, 221, 20)) + [400], right=True, include_lowest=True)
CH["balls_left_bin"] = pd.cut(CH.balls_left, [0, 12, 24, 36, 48, 60, 72, 84, 96, 108, 120], include_lowest=True)
hm = CH.pivot_table(index="runs_left_bin", columns="balls_left_bin", values="chase_win", aggfunc="mean").iloc[::-1]
cnt = CH.pivot_table(index="runs_left_bin", columns="balls_left_bin", values="chase_win", aggfunc="count").iloc[::-1]
fig, ax = plt.subplots(1, 2, figsize=(17, 5.6))
sns.heatmap(hm.where(cnt >= 100), cmap="RdYlGn", vmin=0, vmax=1, annot=True, fmt=".2f", annot_kws={"size": 7}, ax=ax[0], cbar_kws={"label": "share of states won"})
ax[0].set(title="Chase win rate by runs left and balls left (cells with >= 100 states)", xlabel="balls left", ylabel="runs left"); ax[0].tick_params(axis="x", rotation=40)
venue_c = chase.venue.map(canon_venue)
cw = chase.assign(venue=venue_c).groupby("match_id").agg(venue=("venue", "first"), win=("chase_win", "first"))
vv = cw.groupby("venue").win.agg(["mean", "count"]).query("count >= 25").sort_values("mean")
ax[1].barh(vv.index, vv["mean"], color=C["blue"]); ax[1].axvline(mw.mean(), color="black", ls="--", lw=1); ax[1].set(title="Chasing-team win rate by ground (>= 25 matches)", xlabel="share of matches won by the chasing team")
finish("06_domain_chase_heatmap")
R["venue_chase_rate"] = vv["mean"].round(3).to_dict()
say("**Interpretation.** The heat-map is the 'physics' of a T20 chase: the same number of runs left is nearly safe with many balls left and nearly impossible with few; the diagonal band around 50 % marks the situations that are truly open. "
    "Chasing success also differs between grounds (right), so the ground is a plausible feature, though the differences are modest and partly noise for grounds with few matches.")
""")

md(r"""
# 10. Feature Engineering
Raw inputs describe **only the state** (teams, ground, score, wickets, balls, target, runs in the last 30 balls). All derived features are produced by the scikit-learn transformers **`ChaseFeatureBuilder`** and **`InningsFeatureBuilder`** (`backend/cricket_features.py`), the first step of every saved pipeline, so the API computes exactly the same features.

| Group | Features | Why |
|---|---|---|
| Chase arithmetic | `runs_left`, `balls_left`, `wickets_left`, `rrr` (required run rate, capped at 36), `crr` (current run rate), `rrr_minus_crr`, `runs_per_wicket_left`, `par_ratio` (score vs an even chase) | the standard cricket reasoning, in a form a model can use |
| Resources | `resources_left` = (balls left / 120) x (wickets left / 10) | simple Duckworth-Lewis-style measure of batting resources |
| Momentum | `runs_last5`, `last5_rate`, `form_vs_crr` | recent scoring vs the innings average (imputed from the run rate when not supplied) |
| Stage | `phase` = powerplay (overs 1-6), middle (7-15), death (16-20) | scoring behaves differently in each phase |
| Context (tested, then dropped) | `batting_team`, `bowling_team`, `venue_group` (grounds with enough training rows, others merged into 'other ground') | team strength and ground conditions; names are canonicalised; **section 11 shows they hurt validation performance** |
| First innings only | `projected_crr`, `projected_last5`: score + run rate x balls left | the classic projection, given to the model as a feature |

Names are canonicalised (renamed franchises merged, ground spellings unified) and the ground grouping threshold is **learned from training rows only**.
""")
code(r"""
display(CH[ChaseFeatureBuilder.NUM].describe().T.round(2))
ex = chase.sample(3, random_state=7)
display(pd.concat([ex[["batting_team", "bowling_team", "score", "wickets_down", "balls_bowled", "first_total"]].reset_index(drop=True),
                   ChaseFeatureBuilder().fit(chase).transform(ex)[["target", "runs_left", "balls_left", "crr", "rrr", "resources_left", "phase"]].reset_index(drop=True)], axis=1))
""")
md(r"""
**Interpretation.** The table shows the engineered features (for example, a typical state has about 60 balls and 5 wickets left). In the three example rows the raw columns on the left become the arithmetic of the chase on the right; this is what the models actually see.
""")

md(r"""
# 11. Feature Selection
Selection uses the **training matches** (fit) and the **validation matches** (score). Evidence: (1) mutual information of each numeric feature with the label, (2) an **ablation** of feature blocks (a LightGBM classifier scored by ROC-AUC and log-loss on the validation matches), (3) near-duplicate pairs (|r| > 0.9).
The split used here is the formal one of section 12 (declared early because selection needs a validation set).
""")
code(r"""
# chronological split by MATCH: first 80 % of matches = learning pool, last 20 % = test; inside the pool the last 15 % of matches = validation
mdates = chase.groupby("match_id").date.first().sort_values()
ids_sorted = mdates.index.tolist()
n_test = int(round(0.20 * len(ids_sorted))); pool = ids_sorted[:len(ids_sorted) - n_test]; test_ids = set(ids_sorted[len(ids_sorted) - n_test:])
n_val = int(round(0.15 * len(pool))); train_ids = set(pool[:len(pool) - n_val]); val_ids = set(pool[len(pool) - n_val:])
def part(df, ids): return df[df.match_id.isin(ids)].reset_index(drop=True)
tr, va, te = part(chase, train_ids), part(chase, val_ids), part(chase, test_ids)
trval = pd.concat([tr, va]).reset_index(drop=True)
RAW_X = ["batting_team", "bowling_team", "venue", "score", "wickets_down", "balls_bowled", "target", "runs_last_5"]
Xtr, ytr, Xva, yva, Xte, yte, Xtv, ytv = tr[RAW_X], tr.chase_win, va[RAW_X], va.chase_win, te[RAW_X], te.chase_win, trval[RAW_X], trval.chase_win
gtr = tr.match_id.values
print("matches train / validation / test:", len(train_ids), len(val_ids), len(test_ids), "| rows:", len(tr), len(va), len(te))
print("date ranges  train:", tr.date.min().date(), "->", tr.date.max().date(), "| validation:", va.date.min().date(), "->", va.date.max().date(), "| test:", te.date.min().date(), "->", te.date.max().date())
from sklearn.feature_selection import mutual_info_classif
Ftr = ChaseFeatureBuilder().fit(Xtr).transform(Xtr)
sub = np.random.RandomState(0).choice(len(Ftr), 25000, replace=False)
mi = pd.Series(mutual_info_classif(Ftr.loc[sub, ChaseFeatureBuilder.NUM], ytr.values[sub], random_state=RANDOM_STATE), index=ChaseFeatureBuilder.NUM).sort_values(ascending=False)
display(mi.round(3).to_frame("mutual information").T)
""")
code(r"""
NUM_ALL = ChaseFeatureBuilder.NUM
def make_prep(num, cat, scale=True):
    parts = []
    if num: parts.append(("num", StandardScaler() if scale else "passthrough", list(num)))
    if cat: parts.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(cat)))
    return ColumnTransformer(parts)
def quick(num, cat):
    p = Pipeline([("builder", ChaseFeatureBuilder()), ("prep", make_prep(num, cat, scale=False)), ("model", LGBMClassifier(n_estimators=250, learning_rate=0.05, num_leaves=31, min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=RANDOM_STATE, verbose=-1, n_jobs=4))]).fit(Xtr, ytr)
    pr = p.predict_proba(Xva)[:, 1]
    return dict(ROC_AUC=roc_auc_score(yva, pr), LogLoss=log_loss(yva, pr), Accuracy=accuracy_score(yva, pr > .5), n_features=int(p.named_steps["prep"].transform(p.named_steps["builder"].transform(Xva.head(3))).shape[1]))
core = ["runs_left", "balls_left", "wickets_left"]
derived = ["rrr", "crr", "rrr_minus_crr", "runs_per_wicket_left", "par_ratio", "resources_left"]
id_like = ["target", "score"]      # absolute values: together with balls_bowled they pin down WHICH match a row belongs to
momentum = ["runs_last5", "last5_rate", "form_vs_crr"]
abl = pd.DataFrame({"A: runs, balls, wickets left": quick(core, []),
                    "B: A + chase ratios (rrr, crr, resources ...)": quick(core + derived, []),
                    "C: B + momentum (last 5 overs)": quick(core + derived + momentum, []),
                    "D: C + stage of innings (phase)": quick(core + derived + momentum, ["phase"]),
                    "E: D + teams": quick(core + derived + momentum, ["phase", "batting_team", "bowling_team"]),
                    "F: E + ground": quick(core + derived + momentum, ["phase", "batting_team", "bowling_team", "venue_group"]),
                    "G: D + absolute target and score": quick(core + derived + momentum + id_like, ["phase"])}).T
display(abl.round(4))
""")
code(r"""
fig, ax = plt.subplots(1, 2, figsize=(15, 4.4))
ax[0].barh(mi.index[::-1], mi.values[::-1], color=C["violet"]); ax[0].set(title="Mutual information with the label (training data)", xlabel="mutual information (nats)")
a2 = abl.ROC_AUC; ax[1].plot(range(len(a2)), a2.values, marker="o", color=C["orange"])
for i, v in enumerate(a2.values): ax[1].text(i, v + 0.0007, f"{v:.4f}", ha="center", fontsize=8)
ax[1].set_xticks(range(len(a2))); ax[1].set_xticklabels([s.split(":")[0] for s in a2.index]); ax[1].set(title="Ablation: validation ROC-AUC as feature blocks are added", xlabel="feature set (see table)", ylabel="ROC-AUC")
finish("07_feature_selection")
best_blk = abl.ROC_AUC.idxmax()
# decision (evidence-based, see the table): keep the situation features and the stage; drop absolute target / score (they memorise matches) and team / ground identity (they hurt on later matches)
SEL_NUM = core + derived + momentum
SEL_CAT = ["phase"]
gain = {k: abl.ROC_AUC.iloc[i] - abl.ROC_AUC.iloc[i - 1] for i, k in enumerate(abl.index) if i}
R["feature_selection"] = dict(ablation=abl.round(4).to_dict("index"), mutual_info=mi.round(4).to_dict(), selected_numeric=SEL_NUM, selected_categorical=SEL_CAT, near_duplicate_pairs=[(a, b, round(float(r), 3)) for a, b, r in pairs][:10], best_block=best_blk)
say(f"**Interpretation.** The three core quantities (runs, balls, wickets left) already reach validation ROC-AUC {abl.ROC_AUC.iloc[0]:.3f} (log-loss {abl.LogLoss.iloc[0]:.3f}). The chase ratios (B), momentum (C) and the stage of the innings (D) leave it essentially unchanged "
    f"({abl.ROC_AUC.iloc[1]:.3f}, {abl.ROC_AUC.iloc[2]:.3f}, {abl.ROC_AUC.iloc[3]:.3f}): the physics of the chase is fully captured by the core numbers, and the extra features mainly make the signal easier for simple models to use. "
    f"Two blocks clearly **hurt**: adding the **teams** drops AUC to {abl.ROC_AUC.iloc[4]:.3f} and the **ground** to {abl.ROC_AUC.iloc[5]:.3f} (log-loss rises to {abl.LogLoss.iloc[5]:.3f}), and the absolute **target and score** drop it to {abl.ROC_AUC.iloc[6]:.3f} (log-loss {abl.LogLoss.iloc[6]:.3f}). "
    "**Why:** target and score are almost unique to a match, so a flexible model memorises *which training match a row belongs to* instead of learning cricket (the same leakage problem as in section 12); team and ground identity add many sparse columns, and team strength changes from season to season, so what was learned on old seasons does not transfer to later ones. "
    f"**Decision:** keep the situation features and the stage (`phase`); **drop** the absolute `target` / `score` and the team / ground categories from the models. The app still asks for the teams and ground (they label the result and are validated), but, as this evidence shows, the prediction rests on the match situation. "
    "This is a result in itself: *a team's name tells the model less than the state of the match does*.")
""")

md("# 12. Train / Validation / Test Split")
code(r"""
split_tbl = pd.DataFrame({"matches": [len(train_ids), len(val_ids), len(test_ids)], "rows": [len(tr), len(va), len(te)],
                          "from": [tr.date.min().date(), va.date.min().date(), te.date.min().date()], "to": [tr.date.max().date(), va.date.max().date(), te.date.max().date()],
                          "chase win share": [ytr.mean(), yva.mean(), yte.mean()]}, index=["train (68 %)", "validation (12 %)", "test (20 %)"]).round(3)
display(split_tbl)
fig, ax = plt.subplots(figsize=(12, 2.8))
for (nm, d), col in zip([("train", tr), ("validation", va), ("test", te)], [C["blue"], C["orange"], C["aqua"]]):
    x = d.groupby("match_id").date.first(); ax.scatter(x, [nm] * len(x), s=14, color=col, alpha=.6)
ax.set(title="Chronological split by match: the test matches are the most recent 20 %", xlabel="match date")
finish("08_split")
R["split"] = dict(train_matches=len(train_ids), val_matches=len(val_ids), test_matches=len(test_ids), train_rows=int(len(tr)), val_rows=int(len(va)), test_rows=int(len(te)), train_val_rows=int(len(trval)),
                  test_from=str(te.date.min().date()), test_to=str(te.date.max().date()))
""")
md(r"""
**80 / 20 rule, done honestly.** 80 % of the matches (the earlier ones) are available for learning and the **latest 20 % of matches are the test set**, touched once at the end. The learning part is split again: its earlier 85 % trains candidate models and its latest 15 % (validation) is used to compare and choose them.
The split is **by match**, never by row: two consecutive balls of one match are almost identical, so a row-level random split would let the model "see" the test match and report a fake high score. The leakage demonstration below quantifies the difference.
""")
code(r"""
from sklearn.model_selection import train_test_split
lk = Pipeline([("builder", ChaseFeatureBuilder()), ("prep", make_prep(SEL_NUM, SEL_CAT, scale=False)),
               ("model", RandomForestClassifier(n_estimators=120, min_samples_leaf=1, n_jobs=-1, random_state=RANDOM_STATE))])
rows_tr, rows_te = train_test_split(trval, test_size=0.2, random_state=RANDOM_STATE, stratify=trval.chase_win)      # WRONG: random rows
lk.fit(rows_tr[RAW_X], rows_tr.chase_win); leak = roc_auc_score(rows_te.chase_win, lk.predict_proba(rows_te[RAW_X])[:, 1])
lk.fit(tr[RAW_X], tr.chase_win); honest = roc_auc_score(va.chase_win, lk.predict_proba(va[RAW_X])[:, 1])
R["leakage_demo"] = dict(random_row_split_auc=float(leak), match_split_auc=float(honest))
say(f"**Leakage demonstration.** The same unpruned random forest scores ROC-AUC **{leak:.3f}** on a random split of *rows* (neighbouring balls of the same match sit on both sides) but only **{honest:.3f}** on later, unseen matches. "
    "All reported numbers use the match-level chronological split.")
""")

md("# 13. Preprocessing Pipeline")
md(r"""
Every model is one scikit-learn `Pipeline`, so cleaning, encoding and scaling are learned from the training data only and travel with the model into the `.joblib` file:

`raw state` → **ChaseFeatureBuilder** (canonical names, derived features, ground grouping learned on training rows) → **ColumnTransformer** (`StandardScaler` on numeric features, `OneHotEncoder(handle_unknown="ignore")` on teams, ground and stage) → **model**

Missing optional inputs (runs in the last 5 overs) are **imputed from the innings run rate** inside the builder. Unknown teams or grounds are encoded as all-zero rows instead of failing.
""")
code(r"""
def build_cls_pipeline(model, scale=True):
    return Pipeline([("builder", ChaseFeatureBuilder()), ("prep", make_prep(SEL_NUM, SEL_CAT, scale=scale)), ("model", model)])

demo = build_cls_pipeline(LogisticRegression(max_iter=3000, random_state=RANDOM_STATE)).fit(Xtr, ytr)
width = demo.named_steps["prep"].transform(demo.named_steps["builder"].transform(Xva.head(3))).shape[1]
ex_state = pd.DataFrame([dict(batting_team="Chennai Super Kings", bowling_team="Mumbai Indians", venue="Wankhede Stadium, Mumbai", score=120, wickets_down=4, balls_bowled=96, target=178, runs_last_5=None)])
print("design matrix width:", width, "| example: CSK chasing 178, 120/4 after 16 overs -> P(win) =", round(float(demo.predict_proba(ex_state)[0, 1]), 3))
R["n_features_cls"] = int(width)
""")

md("# 14. Baseline Model")
code(r"""
def cls_metrics(y_true, proba, thr=0.5):
    pred = (np.asarray(proba) >= thr).astype(int)
    return dict(Accuracy=accuracy_score(y_true, pred), Precision=precision_score(y_true, pred, zero_division=0), Recall=recall_score(y_true, pred, zero_division=0), F1=f1_score(y_true, pred, zero_division=0),
                ROC_AUC=roc_auc_score(y_true, proba), PR_AUC=average_precision_score(y_true, proba), Brier=brier_score_loss(y_true, proba), LogLoss=log_loss(y_true, np.clip(proba, 1e-6, 1 - 1e-6)))

Fv = ChaseFeatureBuilder().fit(Xtr).transform(Xva)
rule = 1 / (1 + np.exp(-(Fv.crr.values - Fv.rrr.values) * 0.45 - (Fv.wickets_left.values - 5) * 0.2))      # a hand-made rule: current rate vs required rate, adjusted for wickets
BASE = {"Majority class": DummyClassifier(strategy="most_frequent").fit(Xtr, ytr).predict_proba(Xva)[:, 1],
        "Class prior (constant probability)": DummyClassifier(strategy="prior").fit(Xtr, ytr).predict_proba(Xva)[:, 1],
        "Rule: current rate vs required rate": rule}
bm = BASE["Rule: current rate vs required rate"]
BASE_VAL = pd.DataFrame({k: cls_metrics(yva, v) for k, v in BASE.items()}).T
display(BASE_VAL.round(3))
R["baseline_val"] = BASE_VAL.round(4).to_dict("index")
say(f"**Interpretation.** Predicting the majority outcome gives accuracy {BASE_VAL.loc['Majority class','Accuracy']:.3f} with zero recall for the other class; a constant probability has ROC-AUC 0.5. "
    f"The hand-made cricket rule (required rate vs current rate, plus wickets) already reaches accuracy {BASE_VAL.loc['Rule: current rate vs required rate','Accuracy']:.3f} and ROC-AUC {BASE_VAL.loc['Rule: current rate vs required rate','ROC_AUC']:.3f}, "
    "a *strong* baseline that every machine-learning model has to beat to justify itself.")
""")
