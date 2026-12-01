# CDC Diabetes Health Indicators (UCI Machine Learning Repository #891)

- **Canonical source:** UCI Machine Learning Repository, dataset #891
  "CDC Diabetes Health Indicators" —
  https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators
  DOI: 10.24432/C53919
- **Original source:** CDC Behavioral Risk Factor Surveillance System (BRFSS),
  **2015** — U.S. adults, telephone survey. File prepared by Alex Teboul
  (https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset).
- **Content:** 253,680 adults × 23 columns, **no missing values**.
  * Target: `Diabetes_binary` (0 = no diabetes, 1 = prediabetes or diabetes;
    derived by the dataset's authors from BRFSS's four-level diabetes question
    0-3; binary = 1 for levels 2-3). Base rate: 13.93% positive.
  * 21 predictors: 14 binary 0/1 lifestyle/health indicators
    (HighBP, HighChol, CholCheck, Smoker, Stroke, HeartDiseaseorAttack,
    PhysActivity, Fruits, Veggies, HvyAlcoholConsump, AnyHealthcare,
    NoDocbcCost, DiffWalk, Sex) + 7 ordinal/integer variables
    (BMI, GenHlth 1-5, MentHlth 0-30, PhysHlth 0-30, Age 1-13, Education 1-6,
    Income 1-8).
  * `ID`: plain row identifier 0..253,679 (excluded from modeling).

## File
`cdc_diabetes_health_indicators.csv` — 253,680 × 23 (13.5 MB).
**Committed to the repo**: UCI licenses the data under CC-BY-4.0 and CDC BRFSS
data is public domain, so redistribution is permitted (graders need no download).

## How to (re)download
```bash
curl -sSL -o data/cdc/cdc_diabetes_health_indicators.csv \
  https://archive.ics.uci.edu/static/public/891/data.csv
```
This is the repository's canonical file (`data.csv` under the dataset). The "Download"
button on the UCI page currently points at the Kaggle copy, which requires a login;
the static URL is the no-login canonical pull (verified working 2026-12-01). The
notebook's load cell falls back to this same URL if the file is missing.

Also available from the same survey (NOT used in this project): the balanced
70,693-row 50/50 subsample `diabetes_binary_5050split_health_indicators_BRFSS2015.csv`
and the 3-class file `diabetes_012_health_indicators_BRFSS2015.csv`, e.g. at
https://github.com/AlexTeboul/datasets (MIT).

## Variable metadata
`uci891_variable_metadata.json` — raw output of the UCI dataset API
(https://archive.ics.uci.edu/api/dataset?id=891) with the description of every
variable; source of the predictor table in the notebook.
