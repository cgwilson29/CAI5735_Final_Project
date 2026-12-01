"""Standalone re-run of the notebook's computations (same seed/data/models).

Prints every key result so we can verify the notebook's tables and pull the
FILL_* values for the final conclusion cell. Deterministic: SEED=42.

Run: .venv/bin/python _build/measure.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

PROJ = Path(__file__).resolve().parent.parent
SEED = 42
np.random.seed(SEED)

FEATURES = [
    "HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke",
    "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
    "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "GenHlth",
    "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education", "Income",
]
RESPONSE = "Diabetes_binary"

df = pd.read_csv(PROJ / "data" / "cdc" / "cdc_diabetes_health_indicators.csv")
X = df[FEATURES]
y = df[RESPONSE]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=SEED
)
print(f"n={len(df):,}  base rate={y.mean()*100:.2f}%  train={X_train.shape[0]:,}  test={X_test.shape[0]:,}")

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
    y = np.asarray(y_true)
    p = np.asarray(prob_pos)
    n = len(y)
    aucs, sens, specs = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        aucs.append(roc_auc_score(y[idx], p[idx]))
        m = class_metrics(y[idx], p[idx])
        sens.append(m["sensitivity"])
        specs.append(m["specificity"])
    arr = np.array([aucs, sens, specs])
    lo, hi = np.percentile(arr, [2.5, 97.5], axis=1)
    return (lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])


print("\n=== per-model (test set, thr=0.50 unless noted) ===")
PROBS = {}
for name, pipe in MODELS.items():
    pipe.fit(X_train, y_train)
    p = pipe.predict_proba(X_test)[:, 1]
    PROBS[name] = p
    m = class_metrics(y_test.values, p)
    a = roc_auc_score(y_test.values, p)
    print(f"{name:24s} acc={m['accuracy']:.3f} sens={m['sensitivity']:.3f} "
          f"spec={m['specificity']:.3f} AUROC={a:.3f}")

print("\n=== bootstrap 95% CIs (500 resamples of test) ===")
for name in MODELS:
    alo, ahi, slo, shi, plo, phi = bootstrap_ci(y_test.values, PROBS[name])
    print(f"{name:24s} AUC [{alo:.3f},{ahi:.3f}]  sens [{slo:.3f},{shi:.3f}]  "
          f"spec [{plo:.3f},{phi:.3f}]")

print("\n=== new respondents (all models) ===")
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
for name, pipe in MODELS.items():
    p = pipe.predict_proba(new_patients)[:, 1]
    print(f"{name:24s} high-risk P={p[0]:.3f}  low-risk P={p[1]:.3f}")

aucs = {n: roc_auc_score(y_test.values, PROBS[n]) for n in MODELS}
winner = max(aucs, key=aucs.get)
prob = PROBS[winner]
fpr, tpr, thr = roc_curve(y_test.values, prob)
J = tpr - fpr
i = int(J.argmax())
opt_thr = float(thr[i]) if i < len(thr) else 0.5
m_opt = class_metrics(y_test.values, prob, threshold=opt_thr)
m50 = class_metrics(y_test.values, prob, threshold=0.50)
print(f"\n=== winner: {winner} ===")
print(f"AUROC={aucs[winner]:.3f}  Youden-J threshold={opt_thr:.4f}")
print(f"at 0.50:   sens={m50['sensitivity']:.3f} spec={m50['specificity']:.3f} acc={m50['accuracy']:.3f}")
print(f"at opt:    sens={m_opt['sensitivity']:.3f} spec={m_opt['specificity']:.3f} acc={m_opt['accuracy']:.3f}")
print(f"FILL values: BEST={winner} AUC={aucs[winner]:.3f} THR={opt_thr:.2f} "
      f"SENS={m_opt['sensitivity']*100:.0f}% SPEC={m_opt['specificity']*100:.0f}%")

ACCESS = ["CholCheck", "AnyHealthcare", "NoDocbcCost"]
CORE = [c for c in FEATURES if c not in ACCESS]
pipe_core = clone(MODELS[winner])
pipe_core.fit(X_train[CORE], y_train)
auc_core = roc_auc_score(y_test.values, pipe_core.predict_proba(X_test[CORE])[:, 1])
print(f"\n=== access sensitivity ===  full={aucs[winner]:.3f}  core(no access)={auc_core:.3f}  "
      f"gap={aucs[winner]-auc_core:+.3f}")

sub = pd.DataFrame({
    "prob": prob, "y": y_test.values,
    "sex": X_test["Sex"].values, "age": X_test["Age"].values,
})
sub["age_group"] = pd.cut(sub["age"], [0, 5, 10, 13], labels=["18-44", "45-64", "65+"])
print("\n=== subgroup AUROC (test) ===")
for sex, slabel in [(0, "Female"), (1, "Male")]:
    for g in ["18-44", "45-64", "65+"]:
        m = (sub["sex"] == sex) & (sub["age_group"] == g)
        n = int(m.sum())
        a = roc_auc_score(sub.loc[m, "y"], sub.loc[m, "prob"])
        print(f"{slabel:8s} {g:7s} n={n:6d}  base={sub.loc[m,'y'].mean()*100:5.1f}%  AUROC={a:.3f}")
