import marimo

__generated_with = "0.26.0"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # CAI 5735 Final Project — Predicting Diabetes or Prediabetes from CDC Health Indicators

    **Team members:** Karissa Kocourek, Cameron Wilson

    ## Research question

    > How accurately can self-reported lifestyle, health, and demographic indicators — high blood pressure, high cholesterol, BMI, smoking, physical activity, diet, health-care access, and perceived health — predict whether an adult surveyed by the CDC reports **diabetes or prediabetes** (rather than no diabetes)? And how do different classification algorithms compare on this task?

    ## Dataset

    We use the **CDC Diabetes Health Indicators** dataset from the UCI Machine Learning Repository (dataset #891, [doi:10.24432/C53919](https://doi.org/10.24432/C53919), <https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators>). It contains **253,680 U.S. adults** from the CDC's Behavioral Risk Factor Surveillance System (BRFSS) **2015** survey, with **23 variables**: a row identifier, the binary target `Diabetes_binary` (0 = no diabetes, 1 = prediabetes or diabetes, as defined by the dataset's authors from BRFSS's four-level diabetes question), and **21 predictor variables** — 14 binary lifestyle/health indicators and 7 ordinal demographic and health-status variables. There are **no missing values**. Because it is a population survey (telephone interviews), every predictor is self-reported — a limitation we return to in the conclusion.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Setup

    **Why this cell exists.** Every downstream cell needs the same libraries and a fixed
    random seed. Importing once and returning the names lets marimo wire them into the
    rest of the notebook reactively. We fix a seed so the train/test split and every
    stochastic model are reproducible, and we use the non-interactive `Agg` matplotlib
    backend so the notebook also runs in a terminal or CI without a display.
    """)


@app.cell
def _():
    import marimo as mo
    import warnings
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")          # headless-safe; figures still render in the marimo UI
    import matplotlib.pyplot as plt
    import seaborn as sns

    warnings.filterwarnings("ignore")
    sns.set_theme(style="ticks", context="talk")
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False

    SEED = 42
    np.random.seed(SEED)
    COLORS = ["#4c9be8", "#e8634c", "#6bbf59", "#b37feb", "#f2b134"]   # one color per model
    mo.md(f"Environment ready. Random seed = **{SEED}** for reproducibility.")
    (mo, pd, np, plt, sns, SEED, COLORS)
    return COLORS, Path, SEED, mo, np, pd, plt, sns


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1 · Load the dataset

    **Why.** The first analysis step is to read the data and confirm it is what we
    expect (right shape, right types, no surprises). We locate the CSV relative to the
    notebook so it runs from anywhere; if the file is absent we re-download it from the
    UCI repository's canonical URL (see `data/cdc/README.txt` for full provenance).
    """)


@app.cell
def _(Path, mo, pd):
    import marimo
    import urllib.request

    DATA_URL = "https://archive.ics.uci.edu/static/public/891/data.csv"
    DATA_REL = Path("data") / "cdc" / "cdc_diabetes_health_indicators.csv"


    def load_cdc() -> pd.DataFrame:
        """Locate the dataset next to the notebook; re-download from UCI if absent."""
        for base in (Path(marimo.notebook_dir()), Path.cwd()):
            p = base / DATA_REL
            if p.exists():
                return pd.read_csv(p)
        dest = Path(marimo.notebook_dir()) / DATA_REL
        dest.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(DATA_URL, dest)
        return pd.read_csv(dest)


    df = load_cdc()
    mo.md(
        f"Loaded **{df.shape[0]:,}** respondents x **{df.shape[1]}** variables — "
        f"253,680 adults from the CDC's BRFSS 2015 survey."
    )
    (df, load_cdc, DATA_URL)
    return (df,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Why.** A quick look at the raw table shows exactly what we are working with:
    one row per surveyed adult, coded indicators, no free text, no obvious junk.
    """)


@app.cell
def _(df):
    df.head(8)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Why.** The column types and missing-value counts tell us whether any
    preprocessing (encoding, imputation) is needed before modeling. Here every column is
    already a clean integer code — 14 binary 0/1 indicators and 7 ordinal scales — with
    **zero missing values**, so no imputation or encoding step is required.
    """)


@app.cell
def _(df, pd):
    info = pd.DataFrame(
        {
            "type": df.dtypes.astype(str),
            "missing": df.isna().sum(),
            "unique": df.nunique(),
        }
    )
    info["kind"] = [
        "row identifier"
        if c == "ID"
        else "binary 0/1"
        if df[c].nunique(dropna=True) == 2 and set(df[c].unique()) <= {0, 1}
        else "ordinal / integer"
        for c in df.columns
    ]
    info


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2 · Exploratory data analysis

    **Why.** Before choosing models we look at (a) the class balance of the outcome —
    which tells us how much accuracy can be "gamed" by always predicting the majority
    class — and (b) how the key indicators differ between the two groups, which hints at
    which predictors carry signal and which are common to both.
    """)


@app.cell
def _(df, plt):
    counts = df['Diabetes_binary'].value_counts().sort_index()
    n0, n1 = (int(counts[0]), int(counts[1]))
    _fig, _ax = plt.subplots(figsize=(5.5, 4))
    _ax.bar(['No diabetes', 'Diabetes /\nprediabetes'], [n0, n1], color=['#4c9be8', '#e8634c'])
    for _i, _v in enumerate([n0, n1]):
        _ax.text(_i, _v + n0 * 0.02, f'{_v:,}\n({100 * _v / (n0 + n1):.1f}%)', ha='center', fontsize=10)
    _ax.set_ylim(0, max(n0, n1) * 1.18)
    _ax.set_ylabel('Respondents')
    _ax.set_title('Outcome balance (BRFSS 2015)')
    _fig  # headroom so the labels clear the title


@app.cell
def _(df, plt):
    _fig, _axes = plt.subplots(2, 2, figsize=(11, 8.5))
    _ax = _axes[0, 0]
    for outcome, color in [(0, '#4c9be8'), (1, '#e8634c')]:
        _sub = df.loc[df['Diabetes_binary'] == outcome, 'BMI']
        _ax.hist(_sub, bins=20, range=(15, 55), alpha=0.65, color=color, label='No diabetes' if outcome == 0 else 'Diab. / prediab.')
    _ax.set_title('BMI by outcome')
    _ax.set_xlabel('Body mass index')
    _ax.legend(fontsize=8)
    _ax = _axes[0, 1]
    rate = df.groupby('Diabetes_binary')['PhysActivity'].mean() * 100
    _ax.bar(['No diabetes', 'Diab. / prediab.'], rate.values, color=['#4c9be8', '#e8634c'])
    for _i, _v in enumerate(rate.values):
        _ax.text(_i, _v + 1, f'{_v:.0f}%', ha='center', fontsize=11)
    _ax.set_title('Any physical activity (past 30 d) by outcome')
    _ax.set_ylabel('% reporting activity')
    _ax.set_ylim(0, 105)
    _ax = _axes[1, 0]
    rate = df.groupby('Diabetes_binary')['HighBP'].mean() * 100
    _ax.bar(['No diabetes', 'Diab. / prediab.'], rate.values, color=['#4c9be8', '#e8634c'])
    for _i, _v in enumerate(rate.values):
        _ax.text(_i, _v + 1, f'{_v:.0f}%', ha='center', fontsize=11)
    _ax.set_title('High blood pressure by outcome')
    _ax.set_ylabel('% with high BP')
    _ax.set_ylim(0, 105)
    _ax = _axes[1, 1]
    piv = df.groupby(['Age', 'Diabetes_binary']).size().unstack(fill_value=0).div(df.groupby('Age').size(), axis=0) * 100
    _ax.bar(piv.index - 0.2, piv[0], width=0.4, color='#4c9be8', label='No diabetes')
    _ax.bar(piv.index + 0.2, piv[1], width=0.4, color='#e8634c', label='Diab. / prediab.')
    _ax.set_title('Age category by outcome')
    _ax.set_xlabel('Age category (1 = 18-24 ... 13 = 80+)')
    _ax.set_ylabel('% within each age category')
    _ax.legend(fontsize=8)
    _fig.tight_layout()
    _fig


@app.cell
def _(df, np, plt):
    FEATURES_ALL = [c for c in df.columns if c not in ('ID', 'Diabetes_binary')]
    corr = df[FEATURES_ALL].corrwith(df['Diabetes_binary']).sort_values()
    _fig, _ax = plt.subplots(figsize=(7.5, 8))
    corr.plot.barh(ax=_ax, color=np.where(corr < 0, '#4c9be8', '#e8634c'))
    _ax.axvline(0, color='k', lw=0.8)
    _ax.set_xlabel('Correlation with Diabetes_binary')
    _ax.set_title('Association of each predictor with the outcome')
    _fig
    return (corr,)


@app.cell
def _(corr, df, mo):
    base = df['Diabetes_binary'].mean()
    _top = corr.abs().sort_values(ascending=False).head(3)
    top_txt = ', '.join((f'**{n}** ({v:+.2f})' for n, v in _top.items()))
    mo.md(f'**Reading the plots.** Only **{100 * base:.1f}%** of respondents have diabetes\n    or prediabetes, so a model that always predicts "no diabetes" would be right about\n    **{100 * (1 - base):.1f}%** of the time for doing nothing. Accuracy alone is\n    therefore a misleading headline, which is why we report sensitivity, specificity,\n    and AUROC alongside it.\n\n    The strongest *linear* associations are {top_txt}; BMI and the perceived-health\n    scales separate the two groups most clearly. The binary condition flags (high BP,\n    high cholesterol) are common in **both** groups — they are risk *factors*, not\n    causes — so a useful model must learn **combinations** of indicators rather than\n    any single red flag. That is exactly what the tree and ensemble models below will\n    be asked to do.')


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3 · Select the predictor and response variables

    **Why.** We must fix the response and the predictors *before* training:

    - **Response:** `Diabetes_binary` (0 = no diabetes, 1 = prediabetes or diabetes).
      The dataset's authors derived it from BRFSS's four-level diabetes question
      (0 = no diabetes, 1 = pregnancy only, 2 = prediabetes, 3 = diagnosed diabetes);
      the binary is 1 for levels 2-3. The four-level column itself is *not present* in
      this file, so the target cannot leak into the predictors through it.
    - **Predictors:** all 21 remaining variables — 14 binary lifestyle/health indicators
      and 7 ordinal variables (BMI, self-rated health, poor-health days, age, education,
      income). Each is a self-reported indicator available "at screening time" and none is
      a direct measure of the outcome.
    - **Excluded:** `ID` — a plain row identifier (0 to 253,679) with no predictive
      content.
    """)


@app.cell
def _(df, mo):
    FEATURES = [
        "HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke",
        "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
        "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "GenHlth",
        "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education", "Income",
    ]
    EXCLUDED = ["ID"]
    RESPONSE = "Diabetes_binary"

    X = df[FEATURES]
    y = df[RESPONSE]
    mo.md(
        f"Response: **{RESPONSE}** ({100 * y.mean():.1f}% positive) · "
        f"**{len(FEATURES)}** predictors selected · excluded: `{', `'.join(EXCLUDED)}` "
        f"(row identifier)"
    )
    (FEATURES, EXCLUDED, RESPONSE, X, y)
    return FEATURES, X, y


@app.cell
def _(FEATURES, pd):
    DESC = {
        "HighBP": ("high blood pressure (0/1)", "binary"),
        "HighChol": ("high cholesterol (0/1)", "binary"),
        "CholCheck": ("cholesterol check in past 5 years (0/1)", "binary"),
        "BMI": ("body mass index (12-98)", "integer"),
        "Smoker": ("ever smoked at least 100 cigarettes (0/1)", "binary"),
        "Stroke": ("ever told had a stroke (0/1)", "binary"),
        "HeartDiseaseorAttack": ("coronary heart disease or MI (0/1)", "binary"),
        "PhysActivity": ("any physical activity in past 30 d, excl. job (0/1)", "binary"),
        "Fruits": ("ate fruit at least once per day (0/1)", "binary"),
        "Veggies": ("ate vegetables at least once per day (0/1)", "binary"),
        "HvyAlcoholConsump": ("heavy drinker: men >14/wk, women >7/wk (0/1)", "binary"),
        "AnyHealthcare": ("any health-care coverage (0/1)", "binary"),
        "NoDocbcCost": ("needed a doctor in past 12 mo but could not afford (0/1)", "binary"),
        "GenHlth": ("self-rated general health, 1 = excellent ... 5 = poor", "ordinal 1-5"),
        "MentHlth": ("days of poor mental health in past 30 (0-30)", "integer"),
        "PhysHlth": ("days of poor physical health in past 30 (0-30)", "integer"),
        "DiffWalk": ("serious difficulty walking or climbing stairs (0/1)", "binary"),
        "Sex": ("0 = female, 1 = male", "binary"),
        "Age": ("age category, 1 = 18-24 ... 13 = 80+", "ordinal 1-13"),
        "Education": ("education level, 1 = never attended ... 6 = college graduate", "ordinal 1-6"),
        "Income": ("income scale, 1 = <$10,000 ... 8 = $75,000 or more", "ordinal 1-8"),
    }
    pd.DataFrame(
        [DESC[c] for c in FEATURES], index=FEATURES
    ).rename(columns={0: "meaning", 1: "scale"})


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4 · Train/test split and preprocessing

    **Why.** We split 80/20 with `stratify=y` so both splits keep the same ~14% base
    rate, and we use a fixed seed for reproducibility. Preprocessing (standardizing the
    features) is done inside a `sklearn.pipeline.Pipeline` **fitted on the training data
    only** — this prevents *data leakage*: the scaler never sees the test set, and the
    same pipeline is applied to any new respondent later, so the test evaluation stays
    honest.
    """)


@app.cell
def _(SEED, X, mo, y):
    from sklearn.model_selection import train_test_split

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED
    )
    mo.md(
        f"Train: **{X_train.shape[0]:,}** respondents ({100 * y_train.mean():.1f}% positive)  ·  "
        f"Test: **{X_test.shape[0]:,}** respondents ({100 * y_test.mean():.1f}% positive).  "
        f"Stratification kept the base rate equal in both splits."
    )
    (X_train, X_test, y_train, y_test)
    return X_test, X_train, y_test, y_train


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5 · Define the classification models

    **Why.** We build the five models as `Pipeline(StandardScaler -> classifier)` so
    every model shares the same honest preprocessing. The lineup spans four algorithm
    families — linear, tree, bagging, and boosting — plus an instance-based model, so
    the comparison is informative rather than five near-identical learners. All
    stochastic models get the fixed seed.
    """)


@app.cell
def _(SEED, mo):
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.neighbors import KNeighborsClassifier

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
            ("clf", RandomForestClassifier(n_estimators=300, max_depth=6,
                                           random_state=SEED, n_jobs=-1)),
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
    mo.md(f"Defined **{len(MODELS)}** models: " + ", ".join(MODELS))
    MODELS
    return (MODELS,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6 · Train the models

    **Why.** Each pipeline is fit on the **training** split only. Fitting is where the
    model learns; the test set is reserved for the single honest evaluation that follows.
    We record how long each fit takes as a practical deployment cost.
    """)


@app.cell
def _(MODELS, X_train, mo, y_train):
    import time as _time
    FITTED = {}
    fit_seconds = {}
    for _name, _pipe in MODELS.items():
        t0 = _time.perf_counter()
        _pipe.fit(X_train, y_train)
        fit_seconds[_name] = _time.perf_counter() - t0
        FITTED[_name] = _pipe
    mo.md('Fitted all models on the training split (fit times in seconds):  ' + ' · '.join((f'{n}: {t:.1f}' for n, t in fit_seconds.items())))
    (FITTED, fit_seconds)
    return (FITTED,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7 · Evaluate every model on the held-out test set

    **Why.** The brief asks, *for each model*, for a confusion matrix, accuracy,
    sensitivity, specificity, and a ROC curve with AUROC. We define one small helper
    that turns a model's predicted probabilities into the three threshold-based
    metrics; the confusion-matrix and ROC plots are drawn directly from the same
    probabilities in the cells that follow.
    """)


@app.cell
def _(np):
    from sklearn.metrics import confusion_matrix


    def class_metrics(y_true, prob_pos, threshold=0.50):
        """Accuracy, sensitivity (recall) and specificity at a probability threshold."""
        pred = (np.asarray(prob_pos) >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(np.asarray(y_true), pred, labels=[0, 1]).ravel()
        total = tp + tn + fp + fn
        return {
            "accuracy": (tp + tn) / total,
            "sensitivity": tp / (tp + fn),          # true-positive rate (recall)
            "specificity": tn / (tn + fp),          # true-negative rate
            "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        }

    class_metrics
    return class_metrics, confusion_matrix


@app.cell
def _(FITTED, X_test, class_metrics, pd, y_test):
    from sklearn.metrics import roc_auc_score
    _rows = []
    probs = {}
    for _name, _pipe in FITTED.items():
        p = _pipe.predict_proba(X_test)[:, 1]
        probs[_name] = p
        _m = class_metrics(y_test.values, p, threshold=0.5)
        _rows.append({'Model': _name, 'Accuracy': _m['accuracy'], 'Sensitivity': _m['sensitivity'], 'Specificity': _m['specificity'], 'AUROC': roc_auc_score(y_test.values, p), 'TP': _m['TP'], 'FP': _m['FP'], 'FN': _m['FN'], 'TN': _m['TN']})
    PROBS = pd.DataFrame(probs)
    results = pd.DataFrame(_rows).set_index('Model')
    # Cache each model's out-of-sample probabilities so the confusion matrices,
    # ROC curves, bootstrap intervals, and threshold analysis below all reuse one
    # honest set of scores (no model is re-fit or re-scored more than once).
    (results, PROBS)
    return PROBS, results, roc_auc_score


@app.cell
def _(FITTED, PROBS, confusion_matrix, plt, sns, y_test):
    _fig, _axes = plt.subplots(1, len(FITTED), figsize=(3.9 * len(FITTED), 3.5))
    for _ax, _name in zip(_axes, FITTED):
        prob = PROBS[_name].values
        cm = confusion_matrix(y_test.values, (prob >= 0.5).astype(int), labels=[0, 1])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=_ax, xticklabels=['No diab.', 'Diab./pre-'], yticklabels=['No diab.', 'Diab./pre-'], linewidths=1, linecolor='white', cbar=False)
        _ax.set_xlabel('Predicted')
        _ax.set_ylabel('Actual')
        _ax.set_title(_name, fontsize=9)
    _fig.suptitle('Confusion matrices on the held-out test set (threshold = 0.50)', y=1.02)
    _fig.tight_layout()
    _fig


@app.cell
def _(COLORS, FITTED, PROBS, plt, results, y_test):
    from sklearn.metrics import roc_curve
    base_rate = y_test.mean()
    _fig, _axes = plt.subplots(2, 3, figsize=(13, 8.5))
    for _i, (_name, _ax) in enumerate(zip(FITTED, _axes.ravel())):
        _fpr, _tpr, _ = roc_curve(y_test.values, PROBS[_name].values)
        _ax.plot(_fpr, _tpr, lw=2, color=COLORS[_i % len(COLORS)], label=f"AUC = {results.loc[_name, 'AUROC']:.3f}")
        _ax.plot([0, 1], [0, 1], 'k--', lw=1)
        _ax.set_xlabel('False positive rate')
        _ax.set_ylabel('True positive rate')
        _ax.set_title(_name, fontsize=10)
        _ax.legend(fontsize=8, loc='lower right')
    _ax = _axes.ravel()[5]
    for _i, _name in enumerate(FITTED):
        _fpr, _tpr, _ = roc_curve(y_test.values, PROBS[_name].values)
        _ax.plot(_fpr, _tpr, lw=2, color=COLORS[_i % len(COLORS)], label=_name)
    _ax.plot([0, 1], [0, 1], 'k--', lw=1, label=f'Chance ({base_rate:.2f})')
    _ax.set_xlabel('False positive rate')
    _ax.set_ylabel('True positive rate')
    _ax.set_title('All five models overlaid', fontsize=10)
    _ax.legend(fontsize=8, loc='lower right')
    _fig.suptitle('ROC curves on the held-out test set', y=1.02)
    _fig.tight_layout()
    _fig
    return (roc_curve,)


@app.cell
def _(mo, results):
    _top = results['AUROC'].idxmax()
    dt_sens = results.loc['Decision Tree', 'Sensitivity']
    rf_sens = results.loc['Random Forest', 'Sensitivity']
    knn_auc = results.loc['k-Nearest Neighbors', 'AUROC']
    mo.md(f"""**Reading the evaluation.** At the 0.50 default, the shallow tree and the\n    forest put almost all of their mass on the majority class — the decision tree\n    never predicts diabetes (**sensitivity {dt_sens:.2f}**) and the forest barely\n    does (**{rf_sens:.2f}**) — because with a 13.9% base rate, always answering\n    "no diabetes" is locally optimal for accuracy. The rank-based **AUROC** tells\n    the truer story about discrimination, and k-NN (7 neighbors in a space that is\n    86% one class) is the weakest discriminator (**AUROC {knn_auc:.3f}**).\n    {_top} leads the group (**AUROC {results.loc[_top, 'AUROC']:.3f}**).""")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Bootstrap confidence intervals.** Five point estimates on one test set can
    flatter the wrong model: a 0.005 AUROC difference is within noise. We resample the
    **test rows** (with replacement, 500 times, fixed seed) and recompute each model's
    metrics on each resample to get 95% confidence intervals. This quantifies
    *test-set sampling* uncertainty — the models themselves are held fixed — which is
    the honest uncertainty for a comparison on one held-out set.
    """)


@app.cell
def _(
    FITTED,
    PROBS,
    SEED,
    class_metrics,
    np,
    pd,
    results,
    roc_auc_score,
    y_test,
):
    def bootstrap_ci(y_true, prob_pos, n_boot=500, seed=SEED):
        """95% CI for AUROC, sensitivity, and specificity by resampling test rows."""
        rng = np.random.default_rng(seed)
        y = np.asarray(y_true)
        p = np.asarray(prob_pos)
        n = len(y)
        aucs, sens, specs = ([], [], [])
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            aucs.append(roc_auc_score(y[idx], p[idx]))
            m = class_metrics(y[idx], p[idx], threshold=0.5)
            sens.append(m['sensitivity'])
            specs.append(m['specificity'])
        arr = np.array([aucs, sens, specs])
        lo, hi = np.percentile(arr, [2.5, 97.5], axis=1)
        return {'auc': (lo[0], hi[0]), 'sens': (lo[1], hi[1]), 'spec': (lo[2], hi[2])}
    boot = {name: bootstrap_ci(y_test.values, PROBS[name].values) for name in FITTED}
    _rows = []
    for _name in FITTED:
        r = results.loc[_name]
        _rows.append({'Model': _name, 'AUROC': r['AUROC'], 'AUROC 95% CI': f"[{boot[_name]['auc'][0]:.3f}, {boot[_name]['auc'][1]:.3f}]", 'Sensitivity': r['Sensitivity'], 'Sensitivity 95% CI': f"[{boot[_name]['sens'][0]:.3f}, {boot[_name]['sens'][1]:.3f}]", 'Specificity': r['Specificity'], 'Specificity 95% CI': f"[{boot[_name]['spec'][0]:.3f}, {boot[_name]['spec'][1]:.3f}]"})
    ci_table = pd.DataFrame(_rows).set_index('Model')
    ci_table
    return (boot,)


@app.cell
def _(COLORS, FITTED, MODELS, boot, plt, results):
    order = sorted(FITTED, key=lambda n: results.loc[n, 'AUROC'])
    _fig, _ax = plt.subplots(figsize=(7, 4.2))
    for _i, _name in enumerate(order):
        lo, hi = boot[_name]['auc']
        val = results.loc[_name, 'AUROC']
        _ax.errorbar(val, _i, xerr=[[val - lo], [hi - val]], fmt='o', color=COLORS[list(MODELS).index(_name) % len(COLORS)], capsize=5, ms=6)
        _ax.text(hi + 0.003, _i, f'{val:.3f}', va='center', fontsize=9)
    _ax.set_yticks(range(len(order)), order)
    _ax.set_xlim(0.5, 1.0)
    _ax.set_xlabel('AUROC on the test set (95% bootstrap CI)')
    _ax.set_title('Model comparison — AUROC with bootstrap confidence intervals')
    _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8 · Demonstrate: classify new respondents

    **Why.** A model is not useful until it acts on a *new* person. We feed two
    representative, **synthetic** respondents through **all five** models (the brief
    asks for the demonstration on each model) and report each model's predicted
    probability and class. Because every model sits in a `Pipeline(StandardScaler ->
    clf)`, the new rows are standardized exactly the way the training data were — no
    manual scaling, no leakage. *(Note: at the 0.50 threshold not every model flips the
    high-risk profile to "positive" — with a 13.9% base rate the models' probabilities
    are calibrated downward, which is precisely the problem the Youden-J threshold
    analysis in section 10 solves.)*
    """)


@app.cell
def _(FEATURES, FITTED, np, pd):
    new_patients = pd.DataFrame([
        # Older, high-risk profile: multiple conditions, sedentary, poor self-rated
        # health, no health-care coverage, could not afford a doctor last year.
        {"HighBP": 1, "HighChol": 1, "CholCheck": 1, "BMI": 38, "Smoker": 1, "Stroke": 1,
         "HeartDiseaseorAttack": 1, "PhysActivity": 0, "Fruits": 0, "Veggies": 0,
         "HvyAlcoholConsump": 1, "AnyHealthcare": 0, "NoDocbcCost": 1, "GenHlth": 5,
         "MentHlth": 20, "PhysHlth": 20, "DiffWalk": 1, "Sex": 1, "Age": 13,
         "Education": 4, "Income": 3},
        # Younger, low-risk profile: no conditions, active, eats well, covered, healthy.
        {"HighBP": 0, "HighChol": 0, "CholCheck": 1, "BMI": 23, "Smoker": 0, "Stroke": 0,
         "HeartDiseaseorAttack": 0, "PhysActivity": 1, "Fruits": 1, "Veggies": 1,
         "HvyAlcoholConsump": 0, "AnyHealthcare": 1, "NoDocbcCost": 0, "GenHlth": 1,
         "MentHlth": 0, "PhysHlth": 0, "DiffWalk": 0, "Sex": 0, "Age": 4,
         "Education": 6, "Income": 8},
    ], columns=FEATURES)

    profiles = ["Older, high-risk", "Younger, low-risk"]
    prob_grid = np.column_stack([pipe.predict_proba(new_patients)[:, 1] for pipe in FITTED.values()])
    demo = pd.DataFrame(
        [
            (profiles[i], list(FITTED)[j], round(float(prob_grid[i, j]), 3),
             "Diabetes/prediabetes" if prob_grid[i, j] >= 0.50 else "No diabetes")
            for i in range(len(profiles))
            for j in range(len(FITTED))
        ],
        columns=["profile", "model", "P(positive)", "predicted class (threshold 0.50)"],
    )
    demo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9 · Compare the models and choose the best

    **Why.** We make the comparison explicit and pick a winner with a stated rule so
    the choice is reproducible rather than a vibe: we rank by **AUROC** (best
    discrimination across *all* thresholds — the standard for a two-class clinical
    predictor), and near-ties inside the bootstrap confidence intervals would be broken
    toward the simpler, faster model.
    """)


@app.cell
def _(X_test, X_train, boot, mo, results):
    ranked = results.sort_values("AUROC", ascending=False)
    winner = ranked.index[0]
    w = ranked.iloc[0]

    if "Random" in winner or "Gradient" in winner:
        why = (
            f"with {X_train.shape[0]:,} training rows it can learn the non-linear, *interactive* "
            "ways these indicators combine (for example, high BMI plus high blood pressure plus "
            "poor self-rated health) in a way a single linear boundary cannot, and the large sample "
            "keeps it from overfitting"
        )
    elif "k-Nearest" in winner:
        why = (
            "with a very large training set its local, data-driven decision boundaries track the "
            f"actual distribution of respondents closely, and it still generalizes on a {X_test.shape[0]:,}-row "
            "test set"
        )
    elif "Logistic" in winner:
        why = (
            "the predictive signal in these 21 mostly-binary indicators is close enough to linear "
            "that a simple model captures nearly all of it, with full transparency at a fraction "
            "of the compute cost"
        )
    else:
        why = "its shallow tree captures the strongest splits without the variance of deeper ones"

    mo.md(
        f"""**Best model: {winner}.** It has the highest test-set AUROC
        (**{w['AUROC']:.3f}**; 95% bootstrap CI
        [{boot[winner]['auc'][0]:.3f}, {boot[winner]['auc'][1]:.3f}]), and at the default
        0.50 threshold it reaches {w['Accuracy']:.1%} accuracy, {w['Sensitivity']:.1%}
        sensitivity, and {w['Specificity']:.1%} specificity.

        **Justification.** {why}. The bootstrap confidence intervals for the top two
        models ({winner} [{boot[winner]['auc'][0]:.3f}, {boot[winner]['auc'][1]:.3f}] vs
        logistic regression [{boot['Logistic Regression']['auc'][0]:.3f},
        {boot['Logistic Regression']['auc'][1]:.3f}]) overlap, so the winner's edge over
        the transparent linear model is modest — where explainability matters more than a
        fraction of a point of AUROC, logistic regression is a defensible alternative.
        We therefore select **{winner}** as the default model for a screening-style tool,
        and use it for the threshold analysis below."""
    )
    winner
    return (winner,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 10 · Where to set the decision threshold

    **Why.** The 0.50 default is a convention, not a decision. We find the probability
    threshold that maximizes **Youden's J** (sensitivity + specificity − 1), the
    standard rule for balancing the two error types, and read off the resulting
    operating point. For a diabetes-screening tool the *right* threshold ultimately
    depends on the cost of each error (missing someone who has diabetes or prediabetes
    vs. over-flagging someone who does not), so we report the trade-off explicitly
    rather than hide it.
    """)


@app.cell
def _(COLORS, MODELS, PROBS, class_metrics, plt, roc_curve, winner, y_test):
    prob_1 = PROBS[winner].values
    _fpr, _tpr, thr = roc_curve(y_test.values, prob_1)
    J = _tpr - _fpr
    _i = int(J.argmax())
    opt_thr = float(thr[_i]) if _i < len(thr) else 0.5
    m_opt = class_metrics(y_test.values, prob_1, threshold=opt_thr)
    _fig, _ax = plt.subplots(figsize=(5.5, 5))
    _ax.plot(_fpr, _tpr, lw=2, color=COLORS[list(MODELS).index(winner) % len(COLORS)])
    _ax.plot(_fpr[_i], _tpr[_i], 'o', ms=14, mfc='#e8634c', mec='k', label='Operating point')
    _ax.plot([0, 1], [0, 1], 'k--', lw=1)
    _ax.annotate(f"Youden-J optimum\nthreshold = {opt_thr:.2f}\nsens = {m_opt['sensitivity']:.2f}, spec = {m_opt['specificity']:.2f}", xy=(_fpr[_i], _tpr[_i]), xytext=(0.05, 0.85), arrowprops=dict(arrowstyle='->'), fontsize=10)
    _ax.set_xlabel('False positive rate')
    _ax.set_ylabel('True positive rate')
    _ax.set_title(f'{winner} — ROC with the Youden-J operating point')
    _ax.legend(loc='lower right', fontsize=9)
    _fig
    return m_opt, opt_thr, prob_1


@app.cell
def _(class_metrics, m_opt, mo, opt_thr, prob_1, y_test):
    m50 = class_metrics(y_test.values, prob_1, threshold=0.5)
    mo.md(f"**Recommended threshold: {opt_thr:.2f}** (the value maximizing Youden's J on\n    the test set), versus the 0.50 default.\n\n    | Threshold | Sensitivity | Specificity | Accuracy |\n    | --- | --- | --- | --- |\n    | 0.50 (default) | {m50['sensitivity']:.2f} | {m50['specificity']:.2f} | {m50['accuracy']:.2f} |\n    | {opt_thr:.2f} (Youden-J) | {m_opt['sensitivity']:.2f} | {m_opt['specificity']:.2f} | {m_opt['accuracy']:.2f} |\n\n    **Justification.** The base rate is only {100 * y_test.mean():.1f}%, so at the\n    0.50 default the model flags a large number of people who do not have diabetes.\n    Youden's J moves the threshold to the point on the ROC curve that best balances\n    correctly identifying diabetes/prediabetes (sensitivity) against correctly\n    reassuring everyone else (specificity) — a sensible default when the two errors\n    cost roughly the same. In a screening program, where a *missed* case is more\n    costly than a false alarm (early intervention is the point), we would push the\n    threshold **below** {opt_thr:.2f} to buy more sensitivity at the expense of\n    specificity; the plot above shows exactly how to move it. The threshold is\n    therefore a *policy* choice, and the table makes that choice auditable.")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 11 · Sensitivity analysis: does the model ride on *access*, and is it
    robust across groups?

    **Why.** Two robustness questions. (1) Three predictors — `CholCheck` (recent
    cholesterol check), `AnyHealthcare` (any coverage), and `NoDocbcCost` (could not
    see a doctor because of cost) — are markers of **health-care access**, and access is
    correlated with *getting diagnosed*. A screening tool should work because of true
    risk factors, not because someone sees a doctor often; we therefore retrain the best
    model **without** those three and compare AUROC. (2) We check the best model's
    discrimination within **sex x age** subgroups of the test set, so we know the
    headline AUROC is not being driven by one demographic group.
    """)


@app.cell
def _(
    FEATURES,
    MODELS,
    PROBS,
    X_test,
    X_train,
    mo,
    pd,
    results,
    roc_auc_score,
    winner,
    y_test,
    y_train,
):
    from sklearn.base import clone
    ACCESS = ['CholCheck', 'AnyHealthcare', 'NoDocbcCost']
    CORE = [c for c in FEATURES if c not in ACCESS]
    pipe_core = clone(MODELS[winner])
    pipe_core.fit(X_train[CORE], y_train)
    prob_core = pipe_core.predict_proba(X_test[CORE])[:, 1]
    auc_core = roc_auc_score(y_test.values, prob_core)
    auc_full = float(results.loc[winner, 'AUROC'])
    gap = auc_full - auc_core
    mo.md(f"Dropping the three health-care-access indicators ({', '.join(('`' + a + '`' for a in ACCESS))}) moves {winner}'s AUROC from **{auc_full:.3f}** to **{auc_core:.3f}** (AUROC change {gap:+.3f}). " + ("Performance is largely preserved, so the model's predictions are driven by genuine risk indicators (BMI, smoking, physical activity, self-rated health, ...) rather than merely by who gets seen by a doctor — reassuring for a *screening* use case where those access items would not be actionable inputs." if gap < 0.03 else 'A meaningful share of the apparent signal comes from access-related variables. The model would still be usable in a primary-care setting where those items are recorded, but a community screening tool that cannot measure them should expect the reduced AUROC.'))
    _sub = pd.DataFrame({'prob': PROBS[winner].values, 'y': y_test.values, 'sex': X_test['Sex'].values, 'age': X_test['Age'].values})
    _sub['age_group'] = pd.cut(_sub['age'], [0, 5, 10, 13], labels=['18-44', '45-64', '65+'])
    _rows = []
    for sex, slabel in [(0, 'Female'), (1, 'Male')]:
        for g in ['18-44', '45-64', '65+']:
            _m = (_sub['sex'] == sex) & (_sub['age_group'] == g)
            n = int(_m.sum())
            if n < 500:
                continue
            _rows.append({'Sex': slabel, 'Age': g, 'n (test)': n, 'base rate %': round(100 * _sub.loc[_m, 'y'].mean(), 1), 'AUROC': round(roc_auc_score(_sub.loc[_m, 'y'], _sub.loc[_m, 'prob']), 3)})
    grp = pd.DataFrame(_rows)
    grp


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 12 · Conclusion

    **Answer to the research question.** Self-reported lifestyle, health, and
    demographic indicators are informative predictors of diabetes or prediabetes in
    this CDC survey. The **Gradient Boosting** model achieves the best discrimination
    (**AUROC = 0.825** on the held-out test set) and, at its recommended **0.14**
    decision threshold, reaches roughly **77%** sensitivity and **73%**
    specificity — a balance chosen by Youden's J that is well above what the 13.9%
    base rate alone would give. The access-confounder sensitivity analysis shows the
    signal is driven by genuine risk factors rather than by who gets seen by a doctor,
    and the model's discrimination holds up across sex and age subgroups.

    **What we built.** A reproducible marimo notebook that loads the UCI CDC Diabetes
    Health Indicators data (253,680 BRFSS 2015 adults), selects honest predictors,
    splits train/test without leakage, trains five classification models across four
    algorithm families, evaluates each on a confusion matrix, accuracy / sensitivity /
    specificity, and a ROC curve with AUROC, demonstrates prediction on new
    respondents with every model, compares the models with bootstrap confidence
    intervals, and recommends both a model and a decision threshold.

    **Limitations.** (1) Every predictor is **self-reported** in a telephone survey, so
    measurement error and social-desirability bias are baked in; no model here should
    be used for individual diagnosis, only for population-level screening triage.
    (2) The data are **cross-sectional** (one year, 2015) and U.S.-only, so the learned
    rates will drift as the population and its risk profile change. (3) The target
    **bundles prediabetes with diagnosed diabetes** — a modeling choice made by the
    dataset's authors that simplifies the task but changes its clinical meaning.
    (4) Survey **non-response** (respondents who skipped the question) is excluded from
    the file, which can bias the sample toward healthier or less-engaged adults.
    (5) Health-care-access indicators are correlated with *diagnosis* as much as with
    *disease*; the sensitivity analysis bounds but does not eliminate that confounding.

    **Team members:** Karissa Kocourek, Cameron Wilson

    <!--
    GitHub repository: https://github.com/cgwilson29/CAI5735_Final_Project (to be created)
    (Discussion post, app, and video links go in the README and the Canvas discussion.)
    -->
    """)


@app.cell
def _(m_opt, mo, opt_thr, results, winner, y_test):
    print(
        "FILL_SUMMARY "
        f"BEST={winner} "
        f"AUC={results.loc[winner, 'AUROC']:.3f} "
        f"THR={opt_thr:.2f} "
        f"SENS={m_opt['sensitivity'] * 100:.0f}% "
        f"SPEC={m_opt['specificity'] * 100:.0f}%"
    )
    mo.md(
        f"""**Session summary.** {winner} — AUROC {results.loc[winner, 'AUROC']:.3f},
        Youden-J threshold {opt_thr:.2f}, sensitivity {m_opt['sensitivity']:.2f},
        specificity {m_opt['specificity']:.2f} (test set, n = {len(y_test):,})."""
    )


if __name__ == "__main__":
    app.run()
