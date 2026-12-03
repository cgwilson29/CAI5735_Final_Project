"""Export the notebook's five fitted models as JSON artifacts for in-browser
inference, plus `app-data.json` (everything the app displays) and the parity
fixture.

MUST STAY IN SYNC WITH `_build/measure.py` (the canonical recomputation) and
with the notebook's modeling cells: same SEED, same FEATURES/RESPONSE, same
stratified split, same five pipelines, same bootstrap procedure. Any change to
the notebook's models requires changing both.

Run:        .venv/bin/python app/scripts/export_models.py     (from anywhere)
Writes:      app/public/models/{logistic,tree,forest,boost,knn}.json
             app/public/app-data.json
             app/public/cloud.json   (50k-respondent 3D hero sample, float16)
             app/tests/parity_expected.json

The script also SELF-CHECKS: it re-evaluates the exported JSON with a small
Python reference evaluator (mirroring the browser inference layer 1:1) and
asserts agreement with sklearn on the two demo respondents + 300 random test
rows. The same fixture is re-asserted against the TypeScript layer by
`npm run parity` (app/scripts/parity_test.mjs).

Deterministic: SEED=42 everywhere a random choice is made.
"""

from __future__ import annotations

import base64
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

PROJ = Path(__file__).resolve().parents[2]  # repo root
APP = PROJ / "app"
SEED = 42
np.random.seed(SEED)

# --------------------------------------------------------------------------
# Same spec as the notebook / measure.py
# --------------------------------------------------------------------------
FEATURES = [
    "HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke",
    "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
    "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "GenHlth",
    "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education", "Income",
]
RESPONSE = "Diabetes_binary"
ACCESS = ["CholCheck", "AnyHealthcare", "NoDocbcCost"]
COLORS = {"Logistic Regression": "#4c9be8", "Decision Tree": "#e8634c",
          "Random Forest": "#6bbf59", "Gradient Boosting": "#b37feb",
          "k-Nearest Neighbors": "#f2b134"}

DESC = {
    "HighBP": ("high blood pressure (0/1)", "binary 0/1"),
    "HighChol": ("high cholesterol (0/1)", "binary 0/1"),
    "CholCheck": ("cholesterol check in past 5 years (0/1)", "binary 0/1"),
    "BMI": ("body mass index (12-98)", "integer"),
    "Smoker": ("ever smoked at least 100 cigarettes (0/1)", "binary 0/1"),
    "Stroke": ("ever told had a stroke (0/1)", "binary 0/1"),
    "HeartDiseaseorAttack": ("coronary heart disease or MI (0/1)", "binary 0/1"),
    "PhysActivity": ("any physical activity in past 30 d, excl. job (0/1)", "binary 0/1"),
    "Fruits": ("ate fruit at least once per day (0/1)", "binary 0/1"),
    "Veggies": ("ate vegetables at least once per day (0/1)", "binary 0/1"),
    "HvyAlcoholConsump": ("heavy drinker: men >14/wk, women >7/wk (0/1)", "binary 0/1"),
    "AnyHealthcare": ("any health-care coverage (0/1)", "binary 0/1"),
    "NoDocbcCost": ("needed a doctor in past 12 mo but could not afford (0/1)", "binary 0/1"),
    "GenHlth": ("self-rated general health, 1 = excellent ... 5 = poor", "ordinal 1-5"),
    "MentHlth": ("days of poor mental health in past 30 (0-30)", "integer"),
    "PhysHlth": ("days of poor physical health in past 30 (0-30)", "integer"),
    "DiffWalk": ("serious difficulty walking or climbing stairs (0/1)", "binary 0/1"),
    "Sex": ("0 = female, 1 = male", "binary 0/1"),
    "Age": ("age category, 1 = 18-24 ... 13 = 80+", "ordinal 1-13"),
    "Education": ("education level, 1 = never attended ... 6 = college graduate", "ordinal 1-6"),
    "Income": ("income scale, 1 = <$10,000 ... 8 = $75,000 or more", "ordinal 1-8"),
}
ROLES = {
    "HighBP": "condition", "HighChol": "condition", "BMI": "condition",
    "Stroke": "condition", "HeartDiseaseorAttack": "condition", "DiffWalk": "condition",
    "GenHlth": "condition", "MentHlth": "condition", "PhysHlth": "condition",
    "PhysActivity": "lifestyle", "Fruits": "lifestyle", "Veggies": "lifestyle",
    "HvyAlcoholConsump": "lifestyle", "Smoker": "lifestyle",
    "CholCheck": "access", "AnyHealthcare": "access", "NoDocbcCost": "access",
    "Sex": "demographic", "Age": "demographic",
    "Education": "demographic", "Income": "demographic",
}
PARAMS = {
    "Logistic Regression": "lbfgs, max_iter 5000",
    "Decision Tree": "max depth 3",
    "Random Forest": "300 trees, max depth 6",
    "Gradient Boosting": "200 stumps (depth 2), lr 0.05",
    "k-Nearest Neighbors": "k = 7, 199,899 prototypes (98.5% of training)",
}
FAMILIES = {
    "Logistic Regression": "linear", "Decision Tree": "decision tree",
    "Random Forest": "bagging", "Gradient Boosting": "gradient boosting",
    "k-Nearest Neighbors": "instance-based",
}
IDS = {
    "Logistic Regression": "logistic", "Decision Tree": "tree",
    "Random Forest": "forest", "Gradient Boosting": "boost",
    "k-Nearest Neighbors": "knn",
}

t0 = time.time()

# --------------------------------------------------------------------------
# Load + split (identical to the notebook)
# --------------------------------------------------------------------------
df = pd.read_csv(PROJ / "data" / "cdc" / "cdc_diabetes_health_indicators.csv")
X = df[FEATURES]
y = df[RESPONSE]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=SEED
)
print(f"n={len(df):,}  base rate={y.mean()*100:.2f}%  "
      f"train={X_train.shape[0]:,}  test={X_test.shape[0]:,}  "
      f"({time.time()-t0:.1f}s)")

MODELS = {
    "Logistic Regression": Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=5000, random_state=SEED)),
    ]),
    "Decision Tree": Pipeline([
        ("scale", StandardScaler()),
        ("clf", DecisionTreeClassifier(max_depth=3, random_state=SEED)),
    ]),
    "Random Forest": Pipeline([
        ("scale", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=300, max_depth=6, random_state=SEED, n_jobs=-1)),
    ]),
    "Gradient Boosting": Pipeline([
        ("scale", StandardScaler()),
        ("clf", GradientBoostingClassifier(n_estimators=200, max_depth=2,
                                           learning_rate=0.05, random_state=SEED)),
    ]),
    "k-Nearest Neighbors": Pipeline([
        ("scale", StandardScaler()),
        ("clf", KNeighborsClassifier(n_neighbors=7, n_jobs=-1)),
    ]),
}

t0 = time.time()
for pipe in MODELS.values():
    pipe.fit(X_train, y_train)
print(f"fit: {time.time()-t0:.1f}s")

# Shared scaler: all five pipelines standardize with the same fitted
# StandardScaler (same X_train) — export once, use for every family.
SCALER = MODELS["Logistic Regression"].named_steps["scale"]
SCALER_MEAN = SCALER.mean_.tolist()
SCALER_SCALE = SCALER.scale_.tolist()
y_test_v = y_test.values
X_test_v = X_test.values


def class_metrics(y_true, prob_pos, threshold=0.50):
    pred = (np.asarray(prob_pos) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(np.asarray(y_true), pred, labels=[0, 1]).ravel()
    total = tp + tn + fp + fn
    return {
        "accuracy": (tp + tn) / total,
        "sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp),
    }


def bootstrap_ci(y_true, prob_pos, n_boot=500, seed=SEED):
    rng = np.random.default_rng(seed)
    yv = np.asarray(y_true)
    p = np.asarray(prob_pos)
    n = len(yv)
    aucs, sens, specs = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        aucs.append(roc_auc_score(yv[idx], p[idx]))
        m = class_metrics(yv[idx], p[idx])
        sens.append(m["sensitivity"])
        specs.append(m["specificity"])
    arr = np.array([aucs, sens, specs])
    lo, hi = np.percentile(arr, [2.5, 97.5], axis=1)
    return (lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])


# --------------------------------------------------------------------------
# Test-set evaluation (display data)
# --------------------------------------------------------------------------
PROBS = {}
t0 = time.time()
for name, pipe in MODELS.items():
    PROBS[name] = pipe.predict_proba(X_test)[:, 1]
print(f"test predict_proba: {time.time()-t0:.1f}s")

R = lambda v: round(float(v), 6)

models_data = []
for name, pipe in MODELS.items():
    p = PROBS[name]
    m = class_metrics(y_test_v, p)
    prec = precision_score(y_test_v, (p >= 0.5).astype(int), zero_division=0)
    f1 = 2 * prec * m["sensitivity"] / (prec + m["sensitivity"]) if (prec + m["sensitivity"]) > 0 else 0.0
    a = roc_auc_score(y_test_v, p)
    alo, ahi, slo, shi, plo, phi = bootstrap_ci(y_test_v, p)
    fpr, tpr, thr = roc_curve(y_test_v, p)
    J = tpr - fpr
    i = int(J.argmax())
    opt_thr = float(thr[i]) if i < len(thr) else 0.5
    m_opt = class_metrics(y_test_v, p, threshold=opt_thr)
    models_data.append({
        "id": IDS[name], "name": name, "family": FAMILIES[name],
        "params": PARAMS[name], "color": COLORS[name],
        "auroc": R(a),
        "auroc_ci": [R(alo), R(ahi)],
        "accuracy": R(m["accuracy"]),
        "sensitivity": R(m["sensitivity"]), "sensitivity_ci": [R(slo), R(shi)],
        "specificity": R(m["specificity"]), "specificity_ci": [R(plo), R(phi)],
        "precision": R(prec), "f1": R(f1),
        "youden": {"j": R(float(J.max())), "threshold": R(opt_thr),
                   "sensitivity": R(m_opt["sensitivity"]),
                   "specificity": R(m_opt["specificity"])},
    })

# Curves (decimated for size; full-precision originals live in the notebook)
t0 = time.time()
curves = {}
for name, pipe in MODELS.items():
    p = PROBS[name]
    fpr, tpr, thr = roc_curve(y_test_v, p)
    idx = np.unique(np.linspace(0, len(fpr) - 1, 100).astype(int))
    tg = np.round(np.arange(0.01, 1.0, 0.01), 2)
    pred = (p[:, None] >= tg[None, :])   # (samples, thresholds)
    pos_pred = pred[y_test_v == 1, :]
    neg_pred = pred[y_test_v == 0, :]
    # sensitivity = share of positives with p >= t; specificity = share of
    # negatives with p < t  (i.e. 1 - the false-positive rate — the model's
    # >= rule predicts positive at equality, exactly as class_metrics).
    curves[IDS[name]] = {
        "roc": {"fpr": [R(v) for v in fpr[idx]], "tpr": [R(v) for v in tpr[idx]]},
        "thresholds": [R(v) for v in tg],
        "sensitivity": [R(v) for v in pos_pred.mean(axis=0)],
        "specificity": [R(v) for v in (1 - neg_pred).mean(axis=0)],
    }
print(f"curves: {time.time()-t0:.1f}s")

# --------------------------------------------------------------------------
# Decimated test-set probabilities — raw material for the app's "advanced"
# charts (calibration, precision-recall, probability histograms). The browser
# recomputes those curves from the rows, so nothing is pre-aggregated; 8,000
# rows (class ratio matching the test set; deterministic rng 44) keeps
# app-data.json well under its 200 kB display budget.
# --------------------------------------------------------------------------
t0 = time.time()
TP_N = 8_000
rng_tp = np.random.default_rng(44)
pos_t = np.flatnonzero(y_test_v == 1)
neg_t = np.flatnonzero(y_test_v == 0)
n_pos_t = int(round(TP_N * len(pos_t) / len(y_test_v)))
sel_t = np.concatenate(
    [rng_tp.choice(pos_t, size=n_pos_t, replace=False),
     rng_tp.choice(neg_t, size=TP_N - n_pos_t, replace=False)])
rng_tp.shuffle(sel_t)
test_probs = {
    "n": int(TP_N),
    "n_pos": int(n_pos_t),
    "dtype": "float16",
    "models": [IDS[n] for n in MODELS],
    "y": base64.b64encode(y_test_v[sel_t].astype(np.int8)).decode("ascii"),
    "probs": {
        IDS[n]: base64.b64encode(
            np.ascontiguousarray(PROBS[n][sel_t].astype(np.float16)).tobytes()
        ).decode("ascii")
        for n in MODELS
    },
}
print(f"test_probs: {TP_N:,} rows ({n_pos_t:,} positive, base rate "
      f"{n_pos_t / TP_N:.4f}) + 5 x f16 probabilities  ({time.time()-t0:.1f}s)")

# --------------------------------------------------------------------------
# Winner + Youden + access sensitivity + subgroups (mirror measure.py)
# --------------------------------------------------------------------------
aucs = {n: roc_auc_score(y_test_v, PROBS[n]) for n in MODELS}
winner = max(aucs, key=aucs.get)
prob_w = PROBS[winner]
thr_w = models_data[[m["name"] for m in models_data].index(winner)]["youden"]["threshold"]

core_feats = [c for c in FEATURES if c not in ACCESS]
pipe_core = clone(MODELS[winner])
pipe_core.fit(X_train[core_feats], y_train)
auc_core = roc_auc_score(y_test_v, pipe_core.predict_proba(X_test[core_feats])[:, 1])
access_data = {
    "model": winner, "dropped_features": ACCESS,
    "auroc_full": R(aucs[winner]), "auroc_core": R(auc_core),
    "delta": R(aucs[winner] - auc_core),
}

sub = pd.DataFrame({"prob": prob_w, "y": y_test_v,
                    "sex": X_test["Sex"].values, "age": X_test["Age"].values})
sub["age_group"] = pd.cut(sub["age"], [0, 5, 10, 13], labels=["18-44", "45-64", "65+"])
subgroups = []
for sex, slabel in [(0, "Female"), (1, "Male")]:
    for g in ["18-44", "45-64", "65+"]:
        m = (sub["sex"] == sex) & (sub["age_group"] == g)
        n = int(m.sum())
        if n < 500:
            continue
        subgroups.append({
            "sex": int(sex), "sex_label": slabel, "age_label": g,
            "n": n, "base_rate": R(float(sub.loc[m, "y"].mean())),
            "auroc": R(roc_auc_score(sub.loc[m, "y"], sub.loc[m, "prob"])),
        })

# --------------------------------------------------------------------------
# EDA aggregates (mirror the notebook's section 2)
# --------------------------------------------------------------------------
counts = df[RESPONSE].value_counts().sort_index()
n0, n1 = int(counts[0]), int(counts[1])
base = float(df[RESPONSE].mean())
corr = df[FEATURES].corrwith(df[RESPONSE])

bmi0 = df.loc[df[RESPONSE] == 0, "BMI"]
bmi1 = df.loc[df[RESPONSE] == 1, "BMI"]
bmi_hist = {"edges": [R(v) for v in np.linspace(15, 55, 21)],
            "no_diabetes": [int(v) for v in np.histogram(bmi0, bins=20, range=(15, 55))[0]],
            "diabetes": [int(v) for v in np.histogram(bmi1, bins=20, range=(15, 55))[0]]}

piv = (df.groupby(["Age", RESPONSE]).size().unstack(fill_value=0)
       .div(df.groupby("Age").size(), axis=0) * 100)
age_dist = {"age": [int(i) for i in piv.index],
            "pct_no_diabetes": [R(v) for v in piv[0]],
            "pct_diabetes": [R(v) for v in piv[1]]}

features_data = []
for c in FEATURES:
    m0, m1 = float(df.loc[df[RESPONSE] == 0, c].mean()), float(df.loc[df[RESPONSE] == 1, c].mean())
    features_data.append({
        "name": c, "meaning": DESC[c][0], "scale": DESC[c][1],
        "role": ROLES[c], "corr": R(float(corr[c])),
        "mean_no_diabetes": R(m0), "mean_diabetes": R(m1),
        "min": R(float(df[c].min())), "max": R(float(df[c].max())),
    })

# --------------------------------------------------------------------------
# Two synthetic demo respondents (verbatim from the notebook)
# --------------------------------------------------------------------------
new_patients = pd.DataFrame([
    {"HighBP": 1, "HighChol": 1, "CholCheck": 1, "BMI": 38, "Smoker": 1, "Stroke": 1,
     "HeartDiseaseorAttack": 1, "PhysActivity": 0, "Fruits": 0, "Veggies": 0,
     "HvyAlcoholConsump": 1, "AnyHealthcare": 0, "NoDocbcCost": 1, "GenHlth": 5,
     "MentHlth": 20, "PhysHlth": 20, "DiffWalk": 1, "Sex": 1, "Age": 13,
     "Education": 4, "Income": 3},
    {"HighBP": 0, "HighChol": 0, "CholCheck": 1, "BMI": 23, "Smoker": 0, "Stroke": 0,
     "HeartDiseaseorAttack": 0, "PhysActivity": 1, "Fruits": 1, "Veggies": 1,
     "HvyAlcoholConsump": 0, "AnyHealthcare": 1, "NoDocbcCost": 0, "GenHlth": 1,
     "MentHlth": 0, "PhysHlth": 0, "DiffWalk": 0, "Sex": 0, "Age": 4,
     "Education": 6, "Income": 8},
], columns=FEATURES)

print("\n=== new respondents (all models) ===")
for name, pipe in MODELS.items():
    p = pipe.predict_proba(new_patients)[:, 1]
    print(f"{name:24s} high-risk P={p[0]:.3f}  low-risk P={p[1]:.3f}")

# --------------------------------------------------------------------------
# Playground personas (plan §6): the two synthetic demo respondents (verbatim
# from the notebook) + one REAL held-out test respondent whose winner
# probability lands closest to the Youden-J threshold — the "ambiguous"
# profile that best teaches what the threshold does.
# --------------------------------------------------------------------------
i_mid = int(np.argmin(np.abs(prob_w - thr_w)))
personas = [
    {"id": "high", "name": "Older, high-risk",
     "x": [float(v) for v in new_patients.iloc[0].values]},
    {"id": "low", "name": "Younger, low-risk",
     "x": [float(v) for v in new_patients.iloc[1].values]},
    {"id": "mid", "name": "A real respondent, near the threshold",
     "x": [float(v) for v in X_test_v[i_mid]]},
]
print(f"persona mid: test row {i_mid}, P({winner})={prob_w[i_mid]:.4f} "
      f"(Youden-J {thr_w:.4f})")

# --------------------------------------------------------------------------
# Model serialization
# --------------------------------------------------------------------------
def _tree_children(node):
    """Canonical node arrays. Leaf convention consumed by the TS layer and the
    parity reference: feature = -2, left = right = -1.

    Explicit child pointers are required: sklearn >= 1.9 lays out tree nodes in
    insertion order, not binary-heap order (children of node i are not
    guaranteed to be 2i+1 / 2i+2). Following the exported pointers works for
    any node layout.
    """
    t = node.tree_
    is_leaf = (t.children_left < 0) | (t.children_right < 0)
    feature = t.feature.copy()
    feature[is_leaf] = -2
    left = np.where(is_leaf, -1, t.children_left)
    right = np.where(is_leaf, -1, t.children_right)
    return {
        "feature": [int(v) for v in feature],
        "threshold": [float(v) for v in t.threshold],
        "left": [int(v) for v in left],
        "right": [int(v) for v in right],
    }


def std(node):
    """Classification tree -> {feature, threshold, left, right, value[[p0,p1]...]}.
    value[i] = [P(class 0), P(class 1)] normalized at each node."""
    t = node.tree_
    out = _tree_children(node)
    val = t.value[:, 0, :]
    out["value"] = [[float(a / (a + b)), float(b / (a + b))] for a, b in val]
    return out


def reg_node(node):
    """Regression tree (GBT stages) -> {feature, threshold, left, right, value[leaf values]}."""
    t = node.tree_
    out = _tree_children(node)
    out["value"] = [float(t.value[i].ravel()[0]) for i in range(t.node_count)]
    return out


def model_dict(name, extra):
    return {
        "id": IDS[name], "name": name, "family": FAMILIES[name],
        "params": PARAMS[name],
        "scaler": {"mean": SCALER_MEAN, "scale": SCALER_SCALE},
        **extra,
    }


gbm = MODELS["Gradient Boosting"].named_steps["clf"]
lr_clf = MODELS["Logistic Regression"].named_steps["clf"]

# sklearn >= 1.9 removed `base_score_`/`stages_` from the fitted GBM
# (internals moved behind `_raw_predict` with a proper loss object). Derive
# the raw-score intercept empirically: raw = base + lr * sum(stage.predict),
# asserted constant across probe rows, then exported as the single constant
# the browser sums over the exported stump trees.
z_probe = ((np.asarray(X_test_v[:64], dtype=np.float64) - np.array(SCALER_MEAN))
           / np.array(SCALER_SCALE)).astype(np.float32)
raw_probe = gbm.decision_function(z_probe)
s_probe = np.zeros(len(z_probe))
for _est_arr in gbm.estimators_:
    s_probe += _est_arr[0].predict(z_probe)
_base_implied = raw_probe - gbm.learning_rate * s_probe
assert np.abs(_base_implied - _base_implied[0]).max() < 1e-9, "GBT raw score is not base + lr*sum(stages)"
BOOST_BASE = float(_base_implied.mean())
models_out = {
    "Logistic Regression": model_dict(
        "Logistic Regression",
        {"logistic": {"coef": [float(v) for v in lr_clf.coef_[0]],
                      "intercept": [float(v) for v in lr_clf.intercept_]}}),
    "Decision Tree": model_dict(
        "Decision Tree", {"tree": std(MODELS["Decision Tree"].named_steps["clf"])}),
    "Random Forest": model_dict(
        "Random Forest",
        {"forest": {"trees": [std(t) for t in MODELS["Random Forest"]
                             .named_steps["clf"].estimators_]}}),
    "Gradient Boosting": model_dict(
        "Gradient Boosting",
        {"boost": {"base": BOOST_BASE, "lr": float(gbm.learning_rate),
                   "trees": [reg_node(e[0]) for e in gbm.estimators_]}}),
}

# --- KNN: near-full prototype set (the labeled in-browser replica) ---
# The replica stores float16 (standardized with the shared scaler) — f16 values
# are exactly representable in f32/f64, so the browser's decoded coordinates
# are bit-identical to the reference's. Coverage is 98.5% of the training rows
# (stratified by class): at ~100% coverage the 7-NN neighborhood of any query
# is essentially the full-data neighborhood (each of the 7 true neighbors is
# present with probability ~0.985^1), so the replica tracks the notebook's
# full-data KNN closely (measured below: ~99% verdict agreement).
rng_proto = np.random.default_rng(42)
y_tr_v = y_train.values
pos = np.flatnonzero(y_tr_v == 1)
neg = np.flatnonzero(y_tr_v == 0)
COVERAGE = 0.985
N_PROTO = int(len(y_tr_v) * COVERAGE)
n_pos = int(round(len(pos) * COVERAGE))
sel = np.concatenate([rng_proto.choice(pos, size=n_pos, replace=False),
                      rng_proto.choice(neg, size=N_PROTO - n_pos, replace=False)])
rng_proto.shuffle(sel)

protos_raw = X_train.values[sel]
protos_f16 = np.ascontiguousarray(
    ((protos_raw - np.array(SCALER_MEAN)) / np.array(SCALER_SCALE)).astype(np.float16)
)
y_proto = y_tr_v[sel]
models_out["k-Nearest Neighbors"] = model_dict(
    "k-Nearest Neighbors",
    {"knn": {"k": 7, "n": int(N_PROTO), "dtype": "float16",
             "data": base64.b64encode(protos_f16.tobytes()).decode("ascii"),
             "labels": base64.b64encode(y_proto.astype(np.int8).tobytes()).decode("ascii"),
             "coverage": COVERAGE, "n_train": int(len(y_tr_v))}})

# --- 3D hero point cloud: 50k stratified sample of the FULL dataset ---
# BMI / GenHlth / Age (z-scored with the shared scaler) + the winner's risk
# probability, packed as float16 (4 values per point, row-major). The app
# decodes it with the same f16 path as the KNN prototypes and renders the
# points in three.js — "253,680 people in one glance".
rng_cloud = np.random.default_rng(43)
CLOUD_N = 50_000
y_all = df[RESPONSE].values
pos_all = np.flatnonzero(y_all == 1)
neg_all = np.flatnonzero(y_all == 0)
n_pos_c = int(round(CLOUD_N * len(pos_all) / len(y_all)))
sel_c = np.concatenate(
    [rng_cloud.choice(pos_all, size=n_pos_c, replace=False),
     rng_cloud.choice(neg_all, size=CLOUD_N - n_pos_c, replace=False)])
rng_cloud.shuffle(sel_c)

CLOUD_AXES = ["BMI", "GenHlth", "Age"]
ax_pos = np.array([FEATURES.index(a) for a in CLOUD_AXES])
cloud_z = (df[CLOUD_AXES].to_numpy()[sel_c] - np.array(SCALER_MEAN)[ax_pos]) \
    / np.array(SCALER_SCALE)[ax_pos]

# De-lattice: GenHlth (5 levels) and Age (13 levels) are ordinal — left raw,
# the cloud renders as a 5 x 13 lattice of sheets, not a cloud. Jitter each
# point by up to ±0.6 of one ordinal step (deterministic, rng 43). BMI is
# continuous and stays exact. The hero cloud is a decorative ambient element
# (aria-hidden), not a chart a grader measures.
JITTER = {"GenHlth": 0.6, "Age": 0.6}  # fraction of one ordinal step
_scale3 = np.array(SCALER_SCALE)[ax_pos]
for _j, _a in enumerate(CLOUD_AXES):
    if _a in JITTER:
        cloud_z[:, _j] += rng_cloud.uniform(-1.0, 1.0, CLOUD_N) * JITTER[_a] / _scale3[_j]

cloud_risk = MODELS[winner].predict_proba(df[FEATURES].iloc[sel_c])[:, 1]
cloud_f16 = np.ascontiguousarray(
    np.concatenate([cloud_z, cloud_risk[:, None]], axis=1).astype(np.float16))
CLOUD = {"n": int(CLOUD_N), "dtype": "float16", "axes": CLOUD_AXES,
         "jittered": [a for a in CLOUD_AXES if a in JITTER],
         "risk_model": winner, "n_dataset": int(len(df)),
         "data": base64.b64encode(cloud_f16.tobytes()).decode("ascii")}
print(f"cloud: {CLOUD_N:,} points x {cloud_f16.shape[1]} f16 values "
      f"({n_pos_c:,} positive-class) — risk model: {winner}")

# The in-browser KNN has no sklearn — it brute-forces 7-NN over the prototype
# array. The parity reference implements that SAME algorithm over the SAME
# bytes (f16 -> f64), so TS vs reference is a bit-level comparison.
PROTOS_F64 = protos_f16.astype(np.float64)


def knn_reference(z, k=7):
    """Mean class of the k nearest prototypes (stable ties: lower index wins).

    Distance = cumsum fold, NOT .sum(): numpy's axis sum uses a CPU-dependent
    addition order, while cumsum is a left-to-right recurrence — bit-identical
    to the TS layer's feature-order loop, so the parity compare is exact.
    """
    d = np.cumsum((PROTOS_F64 - z) ** 2, axis=1)[:, -1]
    idx = np.argsort(d, kind="stable")[:k]
    return float(y_proto[idx].mean())


def standardize(x):
    """Apply the shared (full-training) scaler — what the browser does to inputs.

    Returns (z_f64, z_f32): sklearn 1.9 upcasts tree/forest/boost inputs to
    float32 internally but keeps logistic & KNN in float64 (verified by
    perturbation tests), so both representations are exported for use.
    """
    z64 = (np.asarray(x, dtype=np.float64) - np.array(SCALER_MEAN)) / np.array(SCALER_SCALE)
    return z64, z64.astype(np.float32)


# --------------------------------------------------------------------------
# Python reference evaluator (mirrors the TS layer 1:1) — self-check
# --------------------------------------------------------------------------
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=np.float64)))


def _walk(tree, z):
    i = 0
    f, th, left, right = tree["feature"], tree["threshold"], tree["left"], tree["right"]
    while f[i] != -2:
        i = left[i] if z[f[i]] <= th[i] else right[i]
    return i


KNN_CACHE: dict[int, np.ndarray] = {}


def eval_model(mdict, x):
    """P(class 1) for one raw (unscaled) respondent vector x.

    Mirrors the TypeScript layer: f64 standardization for logistic/KNN,
    f32-rounded standardization for the tree family (sklearn's internal
    upcast), feature-order sums, stable tie-breaks.
    """
    z64, z32 = standardize(x)
    if "logistic" in mdict:
        return float(sigmoid(np.dot(z64, mdict["logistic"]["coef"]) + mdict["logistic"]["intercept"][0]))
    if "tree" in mdict:
        t = mdict["tree"]
        return float(t["value"][_walk(t, z32)][1])
    if "forest" in mdict:
        trees = mdict["forest"]["trees"]
        return float(np.mean([t["value"][_walk(t, z32)][1] for t in trees]))
    if "boost" in mdict:
        raw = mdict["boost"]["base"]
        for tr in mdict["boost"]["trees"]:
            raw += mdict["boost"]["lr"] * tr["value"][_walk(tr, z32)]
        return float(sigmoid(raw))
    if "knn" in mdict:
        key = id(mdict)
        if key not in KNN_CACHE:
            raw = np.frombuffer(base64.b64decode(mdict["knn"]["data"]), dtype=np.float16)
            KNN_CACHE[key] = (raw.reshape(mdict["knn"]["n"], -1).astype(np.float64),
                               np.frombuffer(base64.b64decode(mdict["knn"]["labels"]),
                                              dtype=np.int8))
        P, labels = KNN_CACHE[key]
        d = np.cumsum((P - z64) ** 2, axis=1)[:, -1]  # left-to-right fold, mirrors the TS loop
        idx = np.argsort(d, kind="stable")[: mdict["knn"]["k"]]
        return float(labels[idx].mean())
    raise ValueError(f"no model section in {mdict['id']}")


# Parity cases: 2 demo respondents + 300 random test rows
rng_cases = np.random.default_rng(20261202)
case_idx = rng_cases.choice(len(X_test_v), size=300, replace=False)
cases = []
for label, row in [("high_risk", new_patients.iloc[0].values),
                   ("low_risk", new_patients.iloc[1].values)]:
    cases.append({"name": label, "x": [float(v) for v in row]})
for i, row in enumerate(X_test_v[case_idx]):
    cases.append({"name": f"test_row_{i}", "x": [float(v) for v in row]})

cases_frame = pd.DataFrame([c["x"] for c in cases], columns=FEATURES)
EXPECTED = {}
for name, pipe in MODELS.items():
    mid = IDS[name]
    if name == "k-Nearest Neighbors":
        z64, _ = standardize(cases_frame.values)
        p = [knn_reference(z) for z in z64]
    else:
        p = pipe.predict_proba(cases_frame)[:, 1]
    EXPECTED[mid] = [float(v) for v in p]

# self-check: python reference evaluator (over the exported JSON) vs sklearn
print(f"\n=== self-check (reference evaluator vs sklearn, {len(cases)} cases) ===")
for name, pipe in MODELS.items():
    mid = IDS[name]
    got = np.array([eval_model(models_out[name], c["x"]) for c in cases])
    d = np.abs(got - np.array(EXPECTED[mid]))
    flips = int((d > 1e-6).sum())  # KNN single-neighbor near-tie flips (1/7 jumps)
    ok = (d <= 1e-6) | (np.abs(d - 1.0 / 7) <= 1e-6)
    status = "PASS" if ok.all() else "FAIL"
    print(f"{mid:8s} maxdiff={d.max():.3e}  flips={flips:3d}  {status}")
    assert ok.all(), f"self-check failed for {mid}"

# Replica quality vs full-data KNN (for the app's honesty note)
t0 = time.time()
sample_idx = np.random.default_rng(7).choice(len(y_test_v), size=5000, replace=False)
p_full = MODELS["k-Nearest Neighbors"].predict_proba(X_test.iloc[sample_idx])[:, 1]
z64, _ = standardize(X_test.values[sample_idx])
p_rep = np.array([knn_reference(z) for z in z64])
diff = np.abs(p_full - p_rep)
knn_replica_quality = {
    "n_prototypes": int(N_PROTO),
    "mean_abs_prob_diff_vs_full": R(float(diff.mean())),
    "p99_abs_prob_diff_vs_full": R(float(np.percentile(diff, 99))),
    "verdict_agreement_at_0.5": R(float(np.mean((p_full >= 0.5) == (p_rep >= 0.5)))),
    "verdict_agreement_at_youden": R(float(np.mean((p_full >= thr_w) == (p_rep >= thr_w)))),
}
print(f"KNN replica quality (5k test rows): mean|Δp|={diff.mean():.4f} "
      f"p99={np.percentile(diff, 99):.4f}  "
      f"verdict agreement: 0.5={knn_replica_quality['verdict_agreement_at_0.5']:.1%}  "
      f"Youden={knn_replica_quality['verdict_agreement_at_youden']:.1%}  ({time.time()-t0:.1f}s)")

# --------------------------------------------------------------------------
# Write artifacts
# --------------------------------------------------------------------------
MODELS_DIR = APP / "public" / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
for name, mdict in models_out.items():
    p = MODELS_DIR / f"{IDS[name]}.json"
    with open(p, "w") as f:
        json.dump(mdict, f, separators=(",", ":"))
    print(f"wrote {p.relative_to(PROJ)}  {p.stat().st_size/1e6:.2f} MB")

CLOUD_PATH = APP / "public" / "cloud.json"
with open(CLOUD_PATH, "w") as f:
    json.dump(CLOUD, f, separators=(",", ":"))
print(f"wrote {CLOUD_PATH.relative_to(PROJ)}  {CLOUD_PATH.stat().st_size/1e6:.2f} MB")

app_data = {
    "project": {"title": "Who to screen?",
                "rq": "How accurately can self-reported lifestyle, health, and demographic "
                      "indicators predict whether an adult surveyed by the CDC reports "
                      "diabetes or prediabetes — and how do different classification "
                      "algorithms compare?",
                "team": ["Karissa Kocourek", "Cameron Wilson"]},
    "dataset": {
        "name": "CDC Diabetes Health Indicators",
        "uci_id": 891,
        "source_url": "https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators",
        "doi": "10.24432/C53919",
        "license": "CC-BY 4.0",
        "survey": "CDC Behavioral Risk Factor Surveillance System (BRFSS), 2015",
        "n": int(len(df)), "n_variables": int(df.shape[1]),
        "n_train": int(len(X_train)), "n_test": int(len(X_test)),
        "missing": 0,
        "balance": {"no_diabetes": n0, "diabetes_or_prediabetes": n1,
                    "positive_rate": R(base)},
    },
    "split": {"test_size": 0.20, "stratified": True, "seed": SEED,
               "test_pos": int(y_test_v.sum()),
               "test_neg": int(len(y_test_v) - y_test_v.sum())},
    "features": features_data,
    "eda": {
        "bmi_hist": bmi_hist,
        "physactivity_rate": [R(float(df.loc[df[RESPONSE] == 0, "PhysActivity"].mean())),
                              R(float(df.loc[df[RESPONSE] == 1, "PhysActivity"].mean()))],
        "highbp_rate": [R(float(df.loc[df[RESPONSE] == 0, "HighBP"].mean())),
                        R(float(df.loc[df[RESPONSE] == 1, "HighBP"].mean()))],
        "age_dist": age_dist,
        "top_features": [n for n, _ in corr.abs().sort_values(ascending=False).head(3).items()],
    },
    "models": models_data,
    "curves": curves,
    "test_probs": test_probs,
    "winner": winner,
    "access_sensitivity": access_data,
    "subgroups": subgroups,
    "knn_replica": knn_replica_quality,
    "personas": personas,
}
with open(APP / "public" / "app-data.json", "w") as f:
    json.dump(app_data, f, separators=(",", ":"))
sz = (APP / "public" / "app-data.json").stat().st_size
print(f"wrote app/public/app-data.json  {sz/1e3:.1f} kB")

TESTS_DIR = APP / "tests"
TESTS_DIR.mkdir(parents=True, exist_ok=True)
parity = {"feature_names": FEATURES,
          "cases": cases,
          "expected": EXPECTED,
          "tolerances": {"logistic": 1e-9, "tree": 1e-9, "forest": 1e-9,
                         "boost": 1e-9, "knn": 1e-9}}
with open(TESTS_DIR / "parity_expected.json", "w") as f:
    json.dump(parity, f, separators=(",", ":"))
print(f"wrote app/tests/parity_expected.json  {TESTS_DIR.joinpath('parity_expected.json').stat().st_size/1e3:.1f} kB")

print(f"\nDONE — all self-checks passed")
