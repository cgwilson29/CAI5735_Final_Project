# CAI 5735 Final Project — Predicting Diabetes or Prediabetes from CDC Health Indicators

CAI 5735 final project ("build and evaluate classification models").
**Team:** Karissa Kocourek, Cameron Wilson. Contributions: both — in-person
development of the notebook and code, with Cameron finalizing the code; both —
web-app development and testing. All development used Bionic (LM Studio) with a
local Qwen3.8 27B on a MacBook Pro (M5 Max, 128 GB unified memory).

**Links:** [Interactive app (GitHub Pages)](<https://cgwilson29.github.io/CAI5735_Final_Project/>) · [Marimo notebook](https://github.com/cgwilson29/CAI5735_Final_Project/blob/main/cdc_diabetes_analysis.py) · [5-minute walkthrough video](https://youtu.be/kNLgj0SsQPg)

## Question

How accurately can self-reported lifestyle, health, and demographic indicators —
high blood pressure, high cholesterol, BMI, smoking, physical activity, diet,
health-care access, and perceived health — predict whether an adult surveyed by the
CDC reports **diabetes or prediabetes** (rather than no diabetes)? And how do
different classification algorithms compare on this task?

## Data (included in this repository)

| Item | Value |
| --- | --- |
| Dataset | CDC Diabetes Health Indicators — UCI Machine Learning Repository **#891** |
| Link | https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators |
| DOI | [10.24432/C53919](https://doi.org/10.24432/C53919) |
| Original source | CDC Behavioral Risk Factor Surveillance System (BRFSS), 2015 — U.S. adults, telephone survey |
| File | `data/cdc/cdc_diabetes_health_indicators.csv` — 253,680 × 23, no missing values (13.5 MB, committed) |
| License | UCI CC-BY-4.0; CDC BRFSS is public domain — redistribution permitted, so the data lives in this repo |
| Download date | 2026-12-01, from UCI's canonical static URL (see `data/cdc/README.txt`) |

If the file is ever missing, the notebook re-downloads it automatically; the manual
equivalent is:

```bash
curl -sSL -o data/cdc/cdc_diabetes_health_indicators.csv \
  https://archive.ics.uci.edu/static/public/891/data.csv
```

## Environment

Python 3.14.8 in the project venv: `python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt`
(do not `!pip install` inside the notebook).

| Package | Version used |
| --- | --- |
| python | 3.14.8 |
| marimo | 0.26.0 |
| pandas | 3.1.1 |
| numpy | 2.5.5 |
| scikit-learn | 1.9.1 |
| scipy | 1.18.1 |
| matplotlib | 3.11.2 |
| seaborn | 0.13.2 |

Random seed: `SEED = 42` (train/test split and every stochastic model).

## Run order

1. `marimo run cdc_diabetes_analysis.py` — open the analysis notebook (interactive;
   cells run top to bottom; all figures and tables render in the browser).
2. `python cdc_diabetes_analysis.py` — headless verification run (prints the session
   summary; ~1 minute).
3. Optional: `.venv/bin/python _build/measure.py` — standalone re-computation of
   every reported number (per-model metrics, bootstrap CIs, new-respondent
   probabilities, Youden threshold, access + subgroup sensitivity analyses).
4. The notebook was **authored by a generator, not by hand**: `python _build/build_notebook.py`
   writes `_build/cdc_diabetes_analysis.ipynb`, then
   `marimo convert _build/cdc_diabetes_analysis.ipynb -o cdc_diabetes_analysis.py`
   produces the delivered file. Regenerating reproduces the notebook bit-for-bit; the
   generator's `FILL_*` environment variables carry the final conclusion's numbers
   (taken from a real run, so the narrative matches the results).

## Design choices

| Choice | Setting | Reason |
| --- | --- | --- |
| Response | `Diabetes_binary` (0 = no diabetes, 1 = prediabetes or diabetes) | Native binary target as defined by the dataset's authors (BRFSS 4-level → 2-level) |
| Predictors | All 21 remaining variables | Self-reported indicators available "at screening"; none is a direct measure of the outcome |
| Never used | `ID` | Plain row identifier (0..253,679) |
| Split | 80/20, `stratify=y`, seed 42 | Keeps the 13.9% base rate identical in both splits |
| Preprocessing | `StandardScaler` inside each model pipeline | Fitted on training data only — no leakage; applied identically to new respondents |
| Models | 5: logistic regression, depth-3 tree, random forest (300/d6), gradient boosting (200/d2/lr 0.05), k-NN (k=7) | Four algorithm families + instance-based, all sharing one honest preprocessing step |
| Selection rule | Highest test AUROC; near-ties → simpler/faster model | AUROC = discrimination across all thresholds, the standard for a two-class clinical predictor |
| Decision threshold | Youden's J on the winner (**0.14**), reported against the 0.50 default | With a 13.9% base rate, 0.50 is a poor default; J balances the two error types and is re-opened for screening policy |
| Sensitivity analysis | (a) retrain winner without the 3 access-related features; (b) subgroup AUROC by sex × age | Access predicts *diagnosis* as much as disease; the headline must not be driven by one demographic group |

## Results (verified; full narrative in the notebook)

- Winner: **Gradient Boosting**, AUROC **0.825** [95% bootstrap CI 0.820, 0.830];
  at the Youden-J threshold 0.14: sensitivity 0.77, specificity 0.73.
  (Logistic regression 0.819 — intervals overlap; random forest 0.815; depth-3 tree
  0.777; k-NN 0.743.)
- Dropping the three health-care-access indicators changes AUROC by **+0.001** →
  the signal is driven by genuine risk factors, not by who gets seen by a doctor.
- Subgroup AUROC on the test set: **0.71–0.87** across all six sex × age cells.

## Layout

```
cdc_diabetes_analysis.py                    the deliverable: marimo notebook (43 cells)
_build/build_notebook.py                    generator that authors the notebook (source of truth for wording)
_build/build_notebook_heart_failure.py      earlier draft for a different dataset (archived)
_build/measure.py                           standalone re-computation of every reported number
data/cdc/                                   the dataset + provenance + UCI variable metadata
data/README.txt                             dataset index (incl. archived candidates)
requirements.txt                            minimum versions (see table above for what was tested)
app/                                        the interactive app (Vite + React; deploys to the GitHub Pages link above; see app/README.md)
VIDEO_SCRIPT.md                             5-min video filming script (both authors; timed beats + production notes)
```

## AI-use disclosure

The notebook code, generator, analysis scaffold, and the web app were drafted with
AI assistance — Bionic (LM Studio) running a local Qwen3.8 27B on a MacBook Pro
(M5 Max, 128 GB unified memory), sessions of 2026-11-29 to 2026-12-03. All results
were executed and verified locally in the project venv (python 3.14.8) on the
committed dataset, and both authors reviewed every cell; the final wording is ours.

## Submission

- **GitHub repository:** https://github.com/cgwilson29/CAI5735_Final_Project (also provided in the discussion post)
- **Marimo notebook:** [cdc_diabetes_analysis.py](https://github.com/cgwilson29/CAI5735_Final_Project/blob/main/cdc_diabetes_analysis.py) — the full analysis, in-repo; submitted to Canvas Dec 4
- **Interactive app (GitHub Pages):** <https://cgwilson29.github.io/CAI5735_Final_Project/>
- **Video (~5 min, public YouTube):** <https://youtu.be/kNLgj0SsQPg> (filming script: `VIDEO_SCRIPT.md`)
- **Discussion post (one member):** [Canvas](https://ufl.instructure.com/courses/574514/discussion_topics/5444889?entry_id=31346811) (submitted Dec 4)
