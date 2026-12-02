# APP PLAN — CAI 5735 Final Project (GitHub Pages)

Status: **PLANNING — user decisions locked 2026-12-01** (nothing committed/pushed; local working doc)
Date: 2026-12-01 · Source of requirements: `CAI5735 Final Project.pdf` (App Creation + Submission sections)
Companion to: `cdc_diabetes_analysis.py` (the verified notebook) and `README.md`

---

## 1 · What the brief requires of the app (verbatim mapping)

| Brief requirement | Plan coverage |
| --- | --- |
| Hosted via **GitHub Pages** | Static Vite build → `actions/deploy-pages` workflow → `https://cgwilson29.github.io/CAI5735_Final_Project/` |
| **Research question** — state it, explain the problem, justify why it matters | Dedicated section + hero; framing text from the notebook's RQ + "why it matters" (US diabetes/prediabetes burden ~1 in 3 adults) |
| **Dataset** — description, where it came from, relevant columns | Dedicated section: CDC BRFSS 2015, UCI #891 + DOI + public download link, 21-feature table, balance visual |
| **Analysis process** — steps, each model looked at, how evaluated, which decided best | Dedicated section: pipeline diagram (load→select→split→5 models→eval) + the interactive comparison doubles as "each model + evaluation" |
| **Results** — final conclusions, answer to the RQ | Dedicated section: winner, AUROC + CIs, Youden threshold, subgroup + access sensitivity, verdict |
| **Visualizations + interactive elements** | 5-model live comparison, threshold slider, playground predictor, 3D hero, tour, AI assistant |

---

## 2 · Architecture

**Stack (per user direction):** `app/` subfolder — **Vite + React 18 + TypeScript**, charting via **Chart.js** (standard charts) + **D3** (signature multi-curve visuals) + **three.js** (hero only) + **anime.js** (micro-interactions). All client-side; **no runtime server** (Pages is static-only; node is a dev-time tool only).

```
app/
├── src/
│   ├── main.tsx, App.tsx            # state-based section nav (sticky top bar; no router → no 404s on Pages)
│   ├── sections/                    # Hero, ResearchQuestion, Dataset, ModelsComparison, Results, Playground
│   ├── components/                  # ModelChip, ThresholdSlider, ROCChart, ConfusionGrid, SubgroupHeatmap, PersonaPicker, Tour, ChatPanel
│   ├── inference/                   # model runner (LR / DT / RF / GBM / KNN) from exported JSON
│   ├── data/                        # typed views over app-data.json + lazy per-model model JSONs
│   ├── lib/                         # tour (Shepherd), chatbot (WebLLM + fallback + Web Speech)
│   └── theme.css                    # design TOKENS only (see §8)
├── public/models/                   # exported model artifacts (lazy-loaded)
├── public/app-data.json             # results summary: metrics, CIs, ROC/sens/spec curves, subgroups, feature metadata
├── scripts/export_models.py         # run in project venv: refits the 5 models (seed 42) → JSON + app-data.json
├── vite.config.ts                   # base: '/CAI5735_Final_Project/'
└── .github/workflows/deploy-pages.yml   # on push to main: npm ci → build → upload dist (added at build time)
```

**Deployment:** standard `actions/deploy-pages@v4` + `configure-pages@v5` + `upload-pages-artifact` workflow, `pages` environment, building `app/` and uploading `app/dist`. Site base path set in `vite.config.ts`. (Workflow file written at build time; **pushing is Cameron's call**.)

---

## 3 · Model runtime strategy (the key technical decision)

GitHub Pages can't run Python or train anything, so the **real models ship as serializable artifacts** and inference runs in-browser — same models, same seed, same split as the notebook, so app numbers match the notebook exactly.

A single export script (`app/scripts/export_models.py`, run in the project `.venv`) refits the exact 5 pipelines (`train_test_split(0.20, stratify, SEED=42)`) and writes:

| Artifact | Contents | Size (est.) |
| --- | --- | --- |
| `models/logistic.json` | StandardScaler (21 mean/std) + coef + intercept → sigmoid | < 1 KB |
| `models/tree.json` | depth-3 tree nodes (feature idx, threshold, leaf class probs) | < 100 KB |
| `models/forest.json` | 300 trees, each ≤ 127 nodes (max_depth 6) | 2–4 MB (lazy) |
| `models/boost.json` | 200 stumps (max_depth 2) | < 300 KB |
| `models/knn.bin` (+ meta json) | **50,000 stratified training prototypes** as Float32 (base64 in a .json for clean Pages content-type) + k=7 | ~3–4 MB (lazy) |
| `app-data.json` | everything the *display* needs: per-model test metrics, bootstrap CIs, ROC arrays (≈200 pts), sensitivity/specificity-vs-threshold curves (100 pts), Youden point, subgroup AUROC grid, access-sensitivity numbers, feature metadata, EDA aggregates | < 200 KB |

- **Inference layer:** one small TS module implementing `prob(model, respondentVector)` for each family (scaler → linear/tree traversal/boost sum/KNN brute force over prototypes). Predicting 5 models for a new respondent = milliseconds.
- **KNN honesty note (surface it in the app footer/methodology):** the in-browser KNN uses a 50k stratified prototype subset for memory; the notebook (canonical, full 202,944 train rows) remains the source of truth for reported metrics. The app's *reported* numbers come from `app-data.json` (the real run); the KNN replica only powers live predictions, which we label as such. **Decision 2:** KNN stays in the playground as the fifth live model (labeled “lightweight replica” in the UI).
- **Decision 4:** all model JSONs are committed **in the repo** (`app/public/models/`) for fast source access.
- **Everything else (LR/DT/RF/GBM) is a bit-exact replica** of the notebook's fitted models.

---

## 4 · App layout & narrative flow

**IA: one cohesive page, six sections, sticky top nav with scroll-spy.** Default load = a top-to-bottom *story* that mirrors the notebook and the brief's four required blocks in order, so a grader who scrolls sees RQ → dataset → process → results without hunting:

1. **Hero** — title, team, one-line RQ, 3D ambient point cloud (see §8.3), two CTAs: **“Take the tour”** and **“Predict a respondent”**.
2. **Research question** — the question, the problem it addresses, why it matters (US prevalence context), and the honest scope note (screening triage, not diagnosis).
3. **Dataset** — CDC BRFSS 2015 / UCI #891 / DOI / “where it came from” (required), 253,680 adults, balance bar (86.1/13.9 — flagged as a modeling consequence), interactive feature table (hover a row → its correlation bar + role chips: lifestyle / condition / access / demographic).
4. **Models & comparison** — the centerpiece (§5). Also satisfies “analysis process”: a compact pipeline diagram (load → select 21 / exclude ID → stratified split → 5 pipelines → test eval) with each step annotated; “how we evaluated” = the interactive charts; “which is best” = the selection narrative with CIs.
5. **Results** — answer to the RQ (GBM, AUROC 0.825 [0.820–0.830], Youden 0.14 → sens 0.77 / spec 0.73), confidence-interval chart, access-confounder finding (+0.001 → genuine risk factors), subgroup robustness heatmap (0.71–0.87), limitations list, “speak this aloud” (TTS) button.
6. **Playground** — the interactive predictor (§6).

---

## 5 · Interactive model comparison (core user requirement)

Left **control rail** (sticky) + right **chart canvas**:

- **Model chips** (5 toggle cards): each shows fit-time family icon, name, AUROC + CI badge; toggling re-renders every chart on the canvas. “Solo” a model by double-click (dims the rest) — the main anti-clutter control.
- **Global threshold slider** (0.01–0.99): drives all charts simultaneously; presets: **Screening-first / Balanced (Youden 0.14 marker) / Specificity-first**.
- Canvas charts (each a collapsible card, max 3 expanded by default):
  1. **Overlaid ROC curves** (D3): one panel, all selected models + chance line; hover any curve → tooltip (model, FPR, TPR, AUROC); click to focus.
  2. **Sensitivity & Specificity vs threshold** (D3): the signature chart — 5 sens + 5 spec curves; the slider draws a vertical operating line; current operating point dots update live. This single chart *is* the threshold justification, made interactive.
  3. **Confusion-matrix grid**: N mini heatmaps (one per selected model) at the current threshold, with the big-TN dominance explained in a footnote.
  4. *(Advanced, collapsed)* Calibration/reliability curves; precision-recall; predicted-probability distributions (histograms per model).
- Below: **AUROC + CI dot-plot** (already in Results; linked, not duplicated) and a one-paragraph **selection narrative** with the honest “intervals overlap with logistic regression” caveat.

---

## 6 · Playground (predict a new respondent)

- **Form:** 21 inputs grouped into 4 clusters (Conditions / Lifestyle / Access / Demographics & health status) — toggles for the 14 binary features, sliders for the 7 ordinal/integer (BMI 12–98, age category 1–13 with human labels, education 1–6, income 1–8, GenHlth 1–5, poor-health-days 0–30).
- **Personas (one-click):** the notebook's *older high-risk* and *younger low-risk* + a third **mid-risk/ambiguous** profile (probability lands near the threshold — best for teaching the threshold).
- **Output:** for every *selected* model — live probability bar + verdict at the current threshold; a verdict card for the **winner (GBM)** with a plain-language sentence (“At threshold 0.14 this profile is flagged for further testing; the logistic model would not flag at 0.50…”); **“copy share link”** (profile + models + threshold encoded in the URL) and **“speak verdict”** (TTS).
- Honest footer: in-browser replicas; notebook is canonical; screening-triage-only disclaimer.

---

## 7 · Intro experience: guided tour **and** video (decision 5)

- **First load:** after a short delay, an **intro modal** offers the choice: **▶ Watch video** — 16:9 YouTube iframe in a modal (`youtube-nocookie.com` embed; starts muted per browser autoplay policy, click-to-unmute) — or **🚀 Take the guided tour** (Shepherd). The choice is remembered in `localStorage`; closing = skip (no nagging; the button below re-opens it).
- **Persistent “Explore” button** in the nav → re-opens the same **video ↔ tour selector** — the user can switch between the two at any time (covers the brief's “relaunch the tour” requirement for both experiences).
- **Shepherd tour** (~10 steps pinned to real elements): Hero → **RQ card** → Dataset feature table → **Model chips** (“try turning models off”) → **Threshold slider** → Sens/Spec chart → Results verdict → Playground form → Personas → **Chat assistant**. Keyboard-navigable, Skip button, reduced-motion aware.
- **Video config:** `VIDEO_YOUTUBE_ID` constant — empty until the video is uploaded (it is recorded *from the tour* after M5; every member speaks the steps). While empty, the video option shows “coming soon” (disabled) and the tour is unaffected; setting the ID + one redeploy enables it. No broken state at launch.
- Brief synergy: the in-app video button also satisfies “video link” discoverability for graders (the discussion post carries the direct link per the brief).

---

## 8 · Visual & theme system

- **8.1 Tokens:** all colors/typography/radii/motion in `theme.css` as CSS custom properties (2 themes: `dark` default, `light`). “Theme finalized later” = swap token values, zero component changes.
- **8.2 Default “modern & sleek” proposal:** deep slate/navy surfaces, glassy cards (subtle blur + 1px light borders), one gradient accent (teal → violet) reserved for the *positive/risk* semantics, Inter + Space Grotesk, generous whitespace, restrained motion (anime.js count-ups, staggered card reveals, chart draw-in). Risk = warm red/orange, no-diabetes = cool blue (consistent across every chart — a single semantic palette). **Decision 3:** dark-first default approved; the final theme is a token swap at M6 (zero component changes).
- **8.3 Chart assignments:** Chart.js — bars/donuts/histograms/CIs (fast, accessible, responsive). D3 — the two signature visuals (overlaid ROC; sens/spec-vs-threshold) where Chart.js multi-series hover isn't expressive enough. **three.js — hero only**: a 50k-point cloud of real respondents (features → 3D coords: BMI / GenHlth / age category), colored by GBM risk, auto-orbit + drag; doubles as “253,680 people in one glance.” Optional second 3D: none (perf budget; one WebGL context).
- **8.4 anime.js:** section reveals on scroll, metric count-ups (AUROC 0→0.825), chart transitions on threshold drag (short, ≤150 ms, non-disorienting), tour transitions. All gated behind reduced-motion.
- **8.5 Charts are never the only channel:** every chart card has a “view data table” toggle (accessible fallback + good for graders).

---

## 9 · AI chat assistant (text **and** voice, open questions — not canned)

Static-hosting-safe, no backend, no exposed keys:

1. **Primary brain — WebLLM (WebGPU):** a small open model runs fully in-browser (no server, no keys): **Llama-3.2-3B-Instruct** by default, **Qwen2.5-1.5B-Instruct** as the lightweight model — weights stream from the public WebLLM CDN once, then cache in IndexedDB (later visits load in seconds). Seeded with a **project digest system prompt** (~2–3 k tokens baked in: RQ, dataset facts, every model + metric + CI, threshold logic, sensitivity analyses, limitations) so open questions stay grounded in *this* project. Streaming answers render live.
2. **Model management (decision 1):**
   - **20-second gate:** if the 3B isn't ready within 20 s of load start, auto-switch to the 1.5B and notify (“switching to the fast model — the full model keeps downloading in the background”).
   - **Projected-time switch (smarter implementation of the same rule):** WebLLM's `initProgressCallback` reports bytes/percent continuously; we measure transfer rate over the first ~1–2 s and switch *immediately* when the 3B is *projected* to exceed 20 s — no dead time. The hard 20 s watchdog is the backstop.
   - **Progress bar:** always visible while a model loads — model name, percent, MB transferred, ETA; re-segments on a switch.
   - **Manual override:** small model badge in the panel header — **Auto (default) / 3B / 1.5B** — pinning a model disables auto-switch; last choice persists in `localStorage`.
   - **Progressive availability:** the bot is *immediately* usable in the offline knowledge mode below; when a model finishes loading it announces the upgrade and any queued messages are sent seamlessly — the bot is never “dead” while weights stream.
3. **Graceful fallback chain:** WebGPU absent (many Android/older devices) or both models fail → **on-device knowledge mode**: transparent “offline assistant” answering via a curated index of the project's facts (keyword/embedding match over the same digest + a Q&A corpus of ~40 common questions), clearly labeled as limited mode.
4. **Voice (Web Speech API):** mic button = `SpeechRecognition` dictation into the input (interim results shown live); speaker toggle = `SpeechSynthesis` of answers (also used by the “speak verdict” / “speak results” buttons). Works in Chrome/Edge/Safari; hidden where unsupported.
5. **UX:** floating action button (bottom-right) → slide-over panel; starter prompt chips (not the only path); disclaimer line: “an in-browser AI summarizing this project — verify against the notebook for precise numbers.”

---

## 10 · Recommended additions (clutter/flow safeguards + extras)

1. **Single-scroll story spine** (§4) — the flow problem is solved by making the brief's four blocks the page order; tools are embedded where they belong, not on a separate “tools” page.
2. **Anti-clutter controls** (beyond chip-solo): “advanced metrics” collapsed by default; max 3 charts expanded per view; one-click **reset view** per section; chart cards can be collapsed.
3. **Threshold *policy* presets** (Screening / Balanced / Specificity) — turns the brief’s “justify the threshold” into a 2-second interaction with a one-line explanation per preset.
4. **URL-shareable state** (models, threshold, persona) + “copy link” — makes the video/discussion-post demo reproducible.
5. **Subgroup heatmap** (6 sex×age cells, base-rate annotated) in Results — visual proof of robustness without a wall of text.
6. **Methodology accordion** (leakage-prevention, stratified split, bootstrap CIs, KNN-prototype note) — rigor on demand, out of the main flow.
7. **Provenance footer** (DOI, UCI link, download recipe, BRFSS source) in every page footer — the brief’s “state where you got the dataset” made inescapable.
8. **Print stylesheet** → a clean one-page “results sheet” (`window.print`) — bonus for the Canvas submission.
9. **Accessibility pass:** keyboard operable charts, sr-only data tables, contrast-checked token palette, reduced-motion support, ARIA labels on all controls.
10. **“How this was built” modal** → repo + notebook + AI-use disclosure (mirrors README) — graders who click it find a rigorous story.
11. *Optional, if time:* a tiny “your number” easter egg — the user’s own position inside the 3D risk cloud (coarse self-reported inputs). Cheap with the existing cloud; skip if perf budget tight.

---

## 11 · Content sources (all from verified runs — no new analysis)

- Metrics/CIs/curves/subgroups: `measure.py` output (deterministic, seed 42; two runs agreed).
- Feature metadata: `data/cdc/uci891_variable_metadata.json`.
- RQ, narrative, limitations, team: notebook + README.
- `export_models.py` re-derives the models from the committed dataset, so app ↔ notebook agreement is guaranteed and re-checkable.

## 12 · Performance budget (Pages = CDN static)

- First paint: ≤ ~350 KB JS (React + Chart.js core); three.js + D3 + anime lazy after hero idle; model JSONs lazy-loaded on first comparison/playground use; app-data.json (~200 KB) fetched on load (brotli via Pages).
- One WebGL context max; 3D cloud auto-pauses off-screen; KNN brute force over 50k prototypes (typed arrays, SIMD-friendly loops) ≈ single-digit ms.
- Lighthouse target ≥ 90 on the landing (desktop; mobile = graceful non-3D hero).

## 13 · Build milestones (implementation sessions)

| # | Milestone | Ships |
| --- | --- | --- |
| M1 | Scaffold `app/` (Vite/React/TS, tokens, nav, CI workflow file) | skeleton deploys locally |
| M2 | Export pipeline (`export_models.py` → JSONs) + inference layer + unit parity test vs notebook (assert exported-model predictions match notebook's on the 2 test respondents) | bit-parity proof |
| M3 | Sections: Hero(3D), RQ, Dataset | story readable |
| M4 | Comparison (chips, threshold, ROC, sens/spec, CM grid, CIs) + Results (narrative, subgroup heatmap, access finding) | brief boxes ticked |
| M5 | Playground (form, personas, share link, TTS) + **intro experience (video modal ↔ tour selector, “Explore” button)** + Chat (dual WebLLM models, 20 s gate, progress bar, fallback, voice) | all interactive requirements |
| M6 | Polish (anime, a11y, perf, print sheet, **theme token finalization**) → deploy → smoke test → README links → **video recorded from tour → YouTube upload → set `VIDEO_YOUTUBE_ID` → final redeploy** → Canvas/discussion | done |

## 14 · Decisions (locked 2026-12-01) & remaining risks

| # | Question | Decision |
| --- | --- | --- |
| 1 | WebLLM model size | **3B default; auto → 1.5B when load would exceed 20 s** (projected-time switch + hard watchdog); visible progress bar; manual Auto/3B/1.5B override, persisted |
| 2 | KNN in playground | **Kept** — all five models predict live; KNN labeled “lightweight replica”; reported metrics remain the notebook's |
| 3 | Default theme | **Dark-first**; final theme later via token swap (M6) |
| 4 | Model JSONs | **In the repo** (`app/public/models/`) for fast source access |
| 5 | Video vs tour | **“Explore” button + first-load modal with a selector** (YouTube iframe modal ↔ Shepherd tour); `VIDEO_YOUTUBE_ID` config gates the video until upload |

**Remaining risks (mitigations in the plan):**
1. **WebLLM weight sizes vs real-world bandwidth:** 3B q4 weights are ~2 GB — on a typical 100 Mbps connection the projected-time switch will usually route first-time visitors to the 1.5B (~1 GB); 3B is reachable on fast links and caches afterward. Progressive availability (instant offline mode, seamless upgrade) means the bot is never dead.
2. **YouTube autoplay policy:** the embed starts muted (browser rule); a styled “unmute” affordance, not a hidden one.
3. **Video timing:** recorded after M5 — the video option shows “coming soon” until upload; no broken state at launch.
4. **KNN replica divergence** (labeled) affects live KNN predictions only, never the reported metrics.
5. **WebGL perf on low-end mobile:** the hero auto-degrades to a CSS gradient if a runtime frame-rate probe sags.
