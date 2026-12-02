# Model artifacts

This folder is populated by `app/scripts/export_models.py` (milestone M2).
**Do not hand-edit files here** — the export script is the single source of truth.

The script re-fits the exact five pipelines from the notebook (seed 42, 80/20 stratified
split, same feature selection) and serializes them for **in-browser inference**
(GitHub Pages is static hosting — nothing trains or computes server-side):

| File | Model | Contents |
| --- | --- | --- |
| `logistic.json` | Logistic Regression | standardizer (per-feature mean/std) + coefficients + intercept |
| `tree.json` | Decision Tree (depth 3) | node structure + leaf class probabilities |
| `forest.json` | Random Forest (300 trees, depth 6) | full tree ensemble |
| `boost.json` | Gradient Boosting (200 stumps, depth 2) | staged weak learners + final scale factor |
| `knn.json` | k-NN (k=7) | 50,000 stratified training prototypes (Float32) + metadata |

**KNN honesty note (surfaced in the app UI):** the in-browser KNN predicts over a
stratified 50k-row prototype subset to keep memory sane; the notebook's full-data run
(202,944 training rows) remains the source of truth for all reported metrics.
