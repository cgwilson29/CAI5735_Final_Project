# VIDEO SCRIPT — "Who to screen?" · CAI 5735 Final Project

**Target runtime:** ~5:00 (≤ 5 min per the brief) · **Speakers:** Karissa Kocourek + Cameron Wilson (both must speak)
**Use:** screen-capture the live app on **Chrome or Edge** (not Firefox — WebGPU limits can block the in-browser model), 1080p, discrete mic, notifications off, dark or light theme — pick one and stay consistent.
Every number below comes from the verified notebook (seed 42) and matches the app, so no one has to remember different figures.

---

## Production checklist (do this before take 1)

1. Open the app once and let Islet finish loading the model (one-time ~2.3 GB download, cached forever after) — confirm a streamed answer works. Record the takes *after* that warm-up; nothing downloads mid-take.
2. Have the **high-risk persona** one click away in the Playground; the built-in guided tour is your safety net if a live click fumbles.
3. Keep a second browser tab with the GitHub repo open for the closing links.
4. Prefer one continuous take per section; a bad take means re-recording that segment, not the whole video.
5. After upload (public YouTube): paste the ID into `app/src/config.ts` → `VIDEO_YOUTUBE_ID` (the Explore modal flips from "coming soon" to the player automatically), add the link to `README.md`, redeploy.

---

## Run of show (with timing)

| # | Time | Screen | Speaker | Beat |
|---|------|--------|---------|------|
| 1 | 0:00–0:30 | Hero (point cloud + title) | Cameron | Intro + question |
| 2 | 0:30–1:30 | Dataset + feature explorer | Karissa | The data |
| 3 | 1:30–2:30 | Models: pipeline + ROC overlay | Cameron | Method + ranking |
| 4 | 2:30–3:15 | Sens/specificity + confusion + subgroups | Karissa | Operating point + robustness |
| 5 | 3:15–4:15 | Playground personas → Islet chat | Cameron | Hands-on demo |
| 6 | 4:15–4:45 | Scroll up to results/hero | Karissa | Limitations + big picture |
| 7 | 4:45–5:00 | Repo / description card | Both | Close + links |

---

## Script (≈ 700 words of speech)

**1 · Intro — CAMERON** *(hero: 50k-respondent point cloud)*

> Hi — we're Karissa Kocourek and Cameron Wilson, and this is our CAI 5735 final project: *Who to screen?* Every dot behind us is a real respondent from the 2015 CDC Behavioral Risk Factor Survey, colored by a machine-learning model's estimate of their risk of diabetes or prediabetes. The question: how accurately can self-reported lifestyle and health indicators predict that outcome — and which classification algorithm does it best? Here's the data.

**2 · Dataset — KARISSA** *(scroll to Dataset; hover the feature explorer)*

> The dataset is the CDC Diabetes Health Indicators from the UCI Machine Learning Repository — 253,680 U.S. adults, zero missing values. Each person self-reported 21 indicators by phone: fourteen yes-or-no flags — high blood pressure, smoking, no regular doctor — plus seven scaled measures: BMI, self-rated health, mentally and physically unhealthy days, age, education, and income. The outcome is one binary variable: one if the adult reported diabetes or prediabetes, zero otherwise — about 14% of the sample. *(hover a feature in the explorer)* This explorer shows every predictor, its meaning, and how it differs by class — and even the strongest single variable is only weakly predictive, which is exactly why we need a model to combine them.

**3 · Method — CAMERON** *(Models section: pipeline, then ROC overlay)*

> We split the sample 80/20 with stratification and a fixed seed, so every model is judged on the same 50,736 rows it never saw in training. We trained five: logistic regression, a depth-3 decision tree, a random forest, a gradient-boosted tree, and k-nearest neighbors. Because the outcome is 86-to-14 imbalanced, accuracy alone is misleading — a model that always says "no" is 86% accurate. So we compare them by AUROC on the held-out test set, and everything you'll see — ROC curves, sensitivity and specificity, confusion matrices, confidence intervals — comes from that test set. The overlay shows the ranking: gradient boosting leads at 0.825, with logistic regression and the random forest close behind.

**4 · Results — KARISSA** *(sens/specificity chart → confusion grid → subgroup heatmap)*

> A winning model still needs an operating point. At the usual 0.50 cutoff, the boosted model flags only about 16% of true cases. But Youden's J — sensitivity plus specificity minus one — peaks at a threshold of 0.14, trading a little specificity for a big gain: 77% sensitivity with 73% specificity. For a screening task, that's the right trade. And the signal isn't an artifact of access to diagnosis: drop the three health-care-access variables and the AUROC moves by a thousandth. It also holds across all six sex-by-age subgroups, from about 0.71 to 0.87.

**5 · App demo — CAMERON** *(Playground → high-risk persona → Islet)*

> The app makes this hands-on. In the playground you can set all 21 indicators for a fictional adult, or start from one of these three personas — an older high-risk adult, a younger low-risk adult, and a real held-out respondent sitting exactly on the threshold. The five models score them live, and the URL becomes a shareable link with the exact inputs. And if you want to know *why* — Islet, the assistant, runs entirely in your browser: no server, and your messages never leave the page. *(ask: "Why is the threshold so low?")* See — the answer cites the actual numbers from the notebook.

**6 · Limitations — KARISSA** *(scroll back up to results/hero)*

> The findings come with honest limits. Everything is self-reported by phone, from a single year, in one country. The outcome bundles prediabetes with diagnosed diabetes, and survey nonresponse and a decade of prevalence drift are real threats. But the pattern — a realistic base rate, a badly-misset default cutoff, and a model that beats it — is exactly the screening story the data supports.

**7 · Close — BOTH** *(repo on screen / description card)*

> **CAMERON:** The app, the marimo notebook, and all the code are in the GitHub repo linked in the description.
> **BOTH:** Thanks for watching — and who to screen? The data has an answer.

---

## After the video

- [ ] YouTube: public (or unlisted if the instructor prefers), title "CAI 5735 — Who to screen? (app walkthrough)", description with app + notebook + repo links
- [ ] `app/src/config.ts` → `VIDEO_YOUTUBE_ID = "<id>"` → rebuild + push → Explore modal shows the player
- [ ] `README.md` → video link (submission placeholder)
- [ ] Canvas: notebook link/PDF + discussion post (due Dec 5) · two peer replies (Dec 9)
