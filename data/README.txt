# data/ — dataset index

| Folder / file | Dataset | Shape | Status |
| --- | --- | --- | --- |
| `cdc/` | CDC Diabetes Health Indicators — UCI #891 (CDC BRFSS 2015) | 253,680 × 23 | **⭐ used in the final project** (see `cdc/README.txt`) |
| `ckd/` | Chronic Kidney Disease — UCI #336 | 400 × 25 | archived candidate (gitignored; re-downloadable) |
| `support2/` | SUPPORT2 — UCI #880 / OpenML #46860 | 9,105 × 47 | archived candidate (gitignored; re-downloadable) |
| `heart_failure.csv` | Heart Failure Clinical Records — UCI #519 | 299 × 13 | provided-default fallback (gitignored; re-downloadable) |

The final project uses the **CDC** dataset. The others were evaluated during dataset
selection and are kept locally for reference but excluded from the repo
(`.gitignore`); their READMEs in the subfolders document provenance and re-download.

---

## heart_failure.csv (fallback; not used in the final project)

- **Canonical source:** UCI Machine Learning Repository, dataset #519
  "Heart Failure Clinical Records" —
  https://archive.ics.uci.edu/dataset/519/heart%2Bfailure%2Bclinical%2Brecords
  DOI: 10.24432/C5Z89R
- **Original paper:** Chicco, D. & Jurman, G. (2020). "Machine learning can predict
  survival of patients with heart failure from serum creatinine and ejection fraction
  alone." *BMC Medical Informatics and Decision Making* 20, 16.
  https://doi.org/10.1186/s12911-020-1023-5
- **Also on Kaggle:** https://www.kaggle.com/datasets/fedesoriano/heart-failure-clinical-data

299 patients × 13 columns, no missing values. The UCI site restructured its archive
and the old direct-download URL 404s, so this file was fetched from a public mirror of
the identical UCI file:
    https://raw.githubusercontent.com/dimikara/Survival-Prediction-of-Patients-with-Heart-Failure/master/heart_failure_clinical_records_dataset.csv

The dataset is **not** redistributed (`.gitignore` excludes `data/*.csv`); run the
download command above to restore it.
