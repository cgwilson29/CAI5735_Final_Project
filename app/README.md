# CAI 5735 Final Project — Interactive App

The interactive companion to the [marimo notebook](../cdc_diabetes_analysis.py).
A static web app (Vite + React + TypeScript) that tells the project's story —
research question, dataset, model comparison, results — and lets visitors
**compare the five classification models live** and **predict a new respondent**
entirely in the browser.

Publishes to <https://cgwilson29.github.io/CAI5735_Final_Project/> via GitHub Pages
(see [`.github/workflows/deploy-pages.yml`](../.github/workflows/deploy-pages.yml)).
The full architecture and plan live in [`APP_PLAN.md`](../APP_PLAN.md) at the repo root.

## Develop

```sh
npm install
npm run dev        # http://localhost:5173
npm run build      # type-checks (tsc), then builds to dist/
npm run preview    # serve the production build locally
```

Node ≥ 20.19. In CI the build targets the `/CAI5735_Final_Project/` base path;
locally it stays at `/`.

## Where the content comes from

Nothing trains in the app. Every displayed number comes from the verified notebook run
(seed 42, 80/20 stratified split, five models on
[UCI #891 — CDC Diabetes Health Indicators](https://archive.ics.uci.edu/dataset/891))
via `public/app-data.json` (milestone M2). The five models ship as small JSON artifacts
in [`public/models/`](public/models/); inference runs client-side in a hand-written
inference layer (`src/inference/`).
