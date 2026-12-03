/**
 * In-browser LLM engine (plan §7C) — WebLLM, dynamically imported ONLY when
 * the user first opens the chat, so the initial bundle never carries it.
 * The type-only import at the top is erased at compile time.
 *
 * Load policy (user decision, 2026-12-02): the 3B model is the default; if
 * the PROJECTED total load exceeds 20 seconds in Auto mode, the 1.5B model
 * is served instead (announced) while the 3B keeps loading in the background
 * — when it finishes, new replies use it (announced). A hard 20-second
 * watchdog is the backstop. No WebGPU → offline-knowledge mode only.
 *
 * Version pin (2026-12-03, chat-bug fix): @mlc-ai/web-llm is pinned at
 * EXACTLY 0.2.87 (no caret in package.json). From 0.2.88+ the bundled model
 * list points model_lib at a flat path under binary-mlc-llm-libs/web-llm-models/
 * that MLC re-organized into versioned dirs (v0_2_87/base/…) without uploading
 * the 0.2_88/0.2_89 binaries → the wasm fetch 404s, CreateMLCEngine rejects,
 * and every model load fails in every browser (chat silently degrades to
 * offline mode). 0.2.87's list matches the UPLOADED v0_2_87/base binaries;
 * both of our models' wasm files 200-verified. Upgrading this dep requires
 * checking the model list's wasm URLs first.
 */

import type { ChatCompletionChunk, InitProgressReport, MLCEngine } from '@mlc-ai/web-llm'

import { loadAppData } from '../data/appData'

export type ModelKey = 'llama-3b' | 'qwen-1.5b'
/** User preference for which engine to run: 'auto' = 3B unless it is slow. */
export type EngineMode = 'auto' | ModelKey

export const MODELS: Record<
  ModelKey,
  { label: string; short: string; mlcId: string; approxMb: number }
> = {
  'llama-3b': {
    label: 'Llama 3.2 3B Instruct',
    short: '3B',
    mlcId: 'Llama-3.2-3B-Instruct-q4f16_1-MLC',
    approxMb: 2300,
  },
  'qwen-1.5b': {
    label: 'Qwen 2.5 1.5B Instruct',
    short: '1.5B',
    mlcId: 'Qwen2.5-1.5B-Instruct-q4f16_1-MLC',
    approxMb: 1250,
  },
}

export const ENGINE_MODE_KEY = 'cai5735-chat-mode'

/** How long a load may take before Auto mode falls back to the 1.5B model. */
export const LOAD_BUDGET_SECONDS = 20

export interface LoadProgress {
  model: ModelKey
  /** 0..100 */
  pct: number
  /** approximate downloaded size in MB */
  mb: number
  /** seconds elapsed so far */
  elapsedSec: number
  /** projected seconds remaining (0 when unknown) */
  etaSec: number
  text: string
}

export type EngineStatus =
  | { phase: 'idle' }
  | { phase: 'loading'; primary: ModelKey; progress: Partial<Record<ModelKey, LoadProgress>> }
  | { phase: 'ready'; serving: ModelKey; loading: ModelKey[] }
  | { phase: 'offline' }
  | { phase: 'error'; message: string }

/**
 * WebGPU capability probe. `navigator.gpu` existing is necessary but not
 * sufficient — sandboxed/embedded panes expose the API without a usable GPU
 * device — so we also ask for an adapter and treat null/throw as
 * unavailable. Async on purpose; boot() awaits it before choosing a path.
 */
export async function webgpuAvailable(): Promise<boolean> {
  if (typeof navigator === 'undefined' || !('gpu' in navigator)) return false
  try {
    const gpu = (navigator as unknown as { gpu: { requestAdapter(): Promise<unknown | null> } }).gpu
    return (await gpu.requestAdapter()) !== null
  } catch {
    return false
  }
}

/** The model a mode wants to serve (auto prefers the 3B). */
export function targetFor(mode: EngineMode): ModelKey {
  return mode === 'auto' ? 'llama-3b' : mode
}

/**
 * Create an engine for `model` (dynamic import of WebLLM itself). Progress
 * is remapped to a uniform shape the UI renders.
 */
export async function bootEngine(
  model: ModelKey,
  onProgress: (p: LoadProgress) => void,
): Promise<MLCEngine> {
  const { CreateMLCEngine } = await import('@mlc-ai/web-llm')
  return CreateMLCEngine(MODELS[model].mlcId, {
    initProgressCallback: (r: InitProgressReport) => {
      const meta = MODELS[model]
      const frac = Math.max(0, Math.min(1, r.progress))
      // timeElapsed/progress = projected total; remaining = total * (1-f).
      const totalSec = r.timeElapsed >= 1 ? r.timeElapsed / Math.max(frac, 0.02) : 0
      onProgress({
        model,
        pct: Math.round(100 * frac),
        mb: frac * meta.approxMb,
        elapsedSec: r.timeElapsed,
        etaSec: totalSec > 0 ? Math.max(0, Math.round(totalSec * (1 - frac))) : 0,
        text: r.text,
      })
    },
  })
}

/* ------------------------------------------------------------------ *
 * Chat plumbing
 * ------------------------------------------------------------------ */

export interface ChatMessage {
  role: 'system' | 'user' | 'assistant'
  content: string
}

/**
 * One streamed completion (0.2.89 streams an AsyncIterable of chunks, which
 * we consume directly). `onDelta` receives each content chunk as it arrives;
 * resolves with the full text, rejects on error, and stops consuming when
 * `signal` aborts.
 */
export async function engineChat(
  engine: MLCEngine,
  messages: ChatMessage[],
  onDelta: (delta: string) => void,
  signal?: AbortSignal,
): Promise<string> {
  let full = ''
  const stream = await engine.chat.completions.create({
    messages,
    temperature: 0.3,
    max_tokens: 480,
    stream: true,
  })
  for await (const chunk of stream as AsyncIterable<ChatCompletionChunk>) {
    if (signal?.aborted) break
    const d = chunk.choices?.[0]?.delta?.content
    if (d) {
      full += d
      onDelta(d)
    }
  }
  return full
}

/* ------------------------------------------------------------------ *
 * Project digest → system prompt (built at runtime from app-data.json
 * so no number can drift from the verified notebook run)
 * ------------------------------------------------------------------ */

export async function buildSystemPrompt(): Promise<string> {
  const d = await loadAppData()
  const w = d.models.find((m) => m.name === d.winner)
  const modelLines = d.models
    .map((m) => {
      const winnerTag = m.name === d.winner ? ' (winner)' : ''
      return (
        `- ${m.name} (${m.family}${winnerTag}): AUROC ${m.auroc.toFixed(3)}` +
        ` [95% CI ${m.auroc_ci[0].toFixed(3)}–${m.auroc_ci[1].toFixed(3)}]; at its Youden threshold ` +
        `${m.youden.threshold.toFixed(2)}: sensitivity ${m.youden.sensitivity.toFixed(1)}%, ` +
        `specificity ${m.youden.specificity.toFixed(1)}%.`
      )
    })
    .join('\n')
  const aurocs = d.subgroups.map((s) => s.auroc)
  const sub = `${Math.min(...aurocs).toFixed(3)}–${Math.max(...aurocs).toFixed(3)}`

  return (
    `You are Islet, the built-in assistant inside an academic web app for the CAI 5735 final project ` +
    `by ${d.project.team.join(' and ')}. The app: ${d.project.title}.\n\n` +
    `Research question: ${d.project.rq}\n\n` +
    `Dataset facts (use these exactly, never invent others):\n` +
    `- ${d.dataset.name}, UCI ML Repository #${d.dataset.uci_id} (doi:${d.dataset.doi}), license ${d.dataset.license}. ` +
    `- Raw source: ${d.dataset.survey}. ${d.dataset.n.toLocaleString('en-US')} U.S. adults, ${d.dataset.n_variables} variables, 0 missing values.\n` +
    `- Target: Diabetes_binary (1 = prediabetes or diabetes). Base rate ${ (100 * d.dataset.balance.positive_rate).toFixed(1)}%.\n` +
    `- Split: stratified 80/20, seed ${d.split.seed} → ${d.dataset.n_train.toLocaleString('en-US')} train / ${d.dataset.n_test.toLocaleString('en-US')} test.\n` +
    `- Predictors: 14 binary lifestyle/health indicators + 7 ordinal variables (BMI, self-rated health, mental/physical health days, age, education, income). All self-reported by phone in 2015.\n\n` +
    `Model results (held-out test set):\n${modelLines}\n\n` +
    `- The decision threshold is ${w ? w.youden.threshold.toFixed(2) : '—'} because Youden's J (sensitivity + specificity − 1) peaks there; with a ` +
    `${(100 * d.dataset.balance.positive_rate).toFixed(1)}% base rate the usual 0.50 cutoff would miss most real cases.\n` +
    `- Dropping the three health-care-access predictors (CholCheck, AnyHealthcare, NoDocbcCost) moves the winner's AUROC by only ` +
    `${d.access_sensitivity.delta.toFixed(3)} — the signal is genuine risk, not access to diagnosis.\n` +
    `- Discrimination holds across sex and age subgroups (AUROC ${sub}).\n\n` +
    `Limitations to volunteer when relevant: all predictors are self-reported (measurement error, social-desirability bias); ` +
    `cross-sectional 2015 U.S. data; the target bundles prediabetes with diagnosed diabetes; survey non-response is excluded; ` +
    `access indicators correlate with diagnosis. This is a screening-triage study, never individual diagnosis.\n\n` +
    `The playground's live predictions run in the visitor's browser (parity-verified replicas); the marimo notebook is the source of truth.\n\n` +
    `Style: be concise (under 120 words) and friendly; use plain language; a number only if it helps. ` +
    `If the user asks for medical advice or a diagnosis, say this tool screens for who should get a blood test and they should see a clinician. ` +
    `If you do not know something about this project, say so briefly instead of guessing.`
  )
}

/* ------------------------------------------------------------------ *
 * Offline knowledge base (no WebGPU / while loading): keyword match
 * over the digest + curated Q&As, clearly labeled as limited
 * ------------------------------------------------------------------ */

interface QA {
  q: string
  keywords: string[]
  a: string
}

const QAS: QA[] = [
  {
    q: 'What dataset is this?',
    keywords: ['dataset', 'data', 'cdc', 'brfss', 'source', 'where', 'uci', 'origin'],
    a: 'It is the CDC Diabetes Health Indicators dataset (UCI Machine Learning Repository #891, CC-BY 4.0) — the 2015 Behavioral Risk Factor Surveillance System: 253,680 U.S. adults, 21 predictors, one binary target, no missing values.',
  },
  {
    q: 'How many respondents are there?',
    keywords: ['respondents', 'people', 'sample', 'size', 'how many', '253'],
    a: '253,680 U.S. adults. The analysis uses a stratified 80/20 split (seed 42): 202,944 rows to train, 50,736 held out to test.',
  },
  {
    q: 'What is the research question?',
    keywords: ['question', 'ask', 'research', 'goal', 'objective'],
    a: 'How accurately can self-reported lifestyle, health, and demographic indicators predict whether an adult reports diabetes or prediabetes — and which of five classifiers does it best?',
  },
  {
    q: 'Which model is best?',
    keywords: ['best', 'win', 'winner', 'top', 'good', 'model', 'classify'],
    a: 'Gradient boosting wins on the held-out test set with AUROC 0.825, but only just — its confidence interval overlaps logistic regression’s, so the linear model is a defensible choice when explainability matters.',
  },
  {
    q: 'Why is the threshold so low?',
    keywords: ['threshold', 'youden', '0.14', 'cutoff', 'decision'],
    a: 'Only ~14% of respondents have diabetes or prediabetes, so the usual 0.50 cutoff would miss most real cases. Youden’s J — sensitivity plus specificity minus one — peaks at about 0.14, which is where sensitivity and specificity balance best (≈77% / ≈73% for the winner).',
  },
  {
    q: 'What is AUROC?',
    keywords: ['auroc', 'roc', 'area', 'curve', 'discrimination'],
    a: 'AUROC is the area under the ROC curve: the chance a random positive case gets a higher predicted probability than a random negative one. It scores overall discrimination, independent of where you set the decision threshold — which is why it, not accuracy, ranks the models here.',
  },
  {
    q: 'Why not use accuracy?',
    keywords: ['accuracy', 'misleading', 'why', 'mislead'],
    a: 'With a 13.9% base rate, a model that always answers “no diabetes” is 86.1% accurate for doing nothing. Accuracy flatters laziness, so the ranking uses AUROC, and the useful numbers are sensitivity and specificity at a justified threshold.',
  },
  {
    q: 'What is prediabetes?',
    keywords: ['prediabetes', 'diabetes', 'target', 'binary', 'condition'],
    a: 'Prediabetes is an intermediate stage — blood sugar above normal but below the diabetes threshold. This dataset’s authors bundle it with diagnosed diabetes into the target variable, which simplifies the modeling task but changes the clinical meaning.',
  },
  {
    q: 'What are the predictors?',
    keywords: ['predictor', 'feature', 'input', 'variable', 'what data'],
    a: '21 self-reported variables: 14 binary indicators (high blood pressure, high cholesterol, BMI category, smoking, stroke, heart disease, physical activity, fruits, vegetables, heavy alcohol, any health care, no doctor cost, walking difficulty) and 7 ordinal ones (general and mental health, physical-health days, age group, education, income).',
  },
  {
    q: 'What does the playground do?',
    keywords: ['playground', 'predict', 'new patient', 'respondent', 'input', 'try'],
    a: 'You describe a person in 21 inputs (or pick a persona) and all five models answer live, in your browser, using replicas verified to match the notebook exactly. The winner’s verdict includes a shareable link.',
  },
  {
    q: 'Is this a diagnosis?',
    keywords: ['diagnosis', 'diagnose', 'medical', 'advice', 'doctor', 'harm', 'safe'],
    a: 'No — this is a screening-triage study. The models decide who deserves the more expensive next step (a blood test); they never say who has diabetes. Any medical decision should be made with a clinician.',
  },
  {
    q: 'Why is this study limited?',
    keywords: ['limitation', 'limit', 'weak', 'problem', 'bias', 'honest'],
    a: 'Main limits: every predictor is self-reported by phone (measurement error, social-desirability bias); the data are cross-sectional (2015, U.S. only); the target bundles prediabetes with diagnosed diabetes; survey non-response is excluded; and access indicators correlate with getting diagnosed — the access-confounder check bounds but does not eliminate that.',
  },
  {
    q: 'Why gradient boosting?',
    keywords: ['gradient', 'boosting', 'gbm', 'xgboost', 'why wins', 'reason'],
    a: 'It has the highest test-set AUROC (0.825) and, with ~200k training rows, it can learn the non-linear, interactive ways these indicators combine — for example high BMI plus high blood pressure plus poor self-rated health — in ways a single linear boundary (logistic regression) cannot.',
  },
  {
    q: 'How do I make a model answer me?',
    keywords: ['load', 'loading', 'wait', 'slow', 'progress', 'webgpu', 'browser'],
    a: 'The first message triggers a one-time model download (your browser caches it). The 3B model is the default; if your connection would make it take more than 20 seconds, I automatically serve the smaller 1.5B model and upgrade when the 3B finishes. Without WebGPU — or on some browsers whose WebGPU limits are too low, notably Firefox — I fall back to an offline knowledge base.',
  },
  {
    q: 'Who made this?',
    keywords: ['who', 'team', 'author', 'made', 'built', 'kari', 'cameron'],
    a: 'Karissa Kocourek and Cameron Wilson, for CAI 5735. Every number on the page comes from the verified marimo notebook (seed 42) — the app displays and interacts, it never retrains.',
  },
  {
    q: 'Which browsers are supported?',
    keywords: ['browser', 'chrome', 'safari', 'edge', 'firefox', 'supported', 'webgpu'],
    a: 'The in-browser model needs WebGPU with a modern capability set — best on recent Chrome, Safari, or Edge. On some browsers (notably Firefox) the GPU limits can be too low for the runtime, in which case Islet answers from the verified project facts instead.',
  },
]

function normalize(s: string): string {
  return s.toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim()
}

/**
 * Offline-mode answer: score curated Q&As by keyword overlap with the
 * question; return the best above a small bar, else an honest "I can help
 * with …" that names examples and its own limitation.
 */
export function offlineAnswer(question: string, note: string): string {
  const words = new Set(normalize(question).split(' ').filter((w) => w.length > 2))
  let best: QA | null = null
  let bestScore = 0
  for (const qa of QAS) {
    const hay = normalize(qa.q + ' ' + qa.keywords.join(' '))
    let score = 0
    for (const w of words) if (hay.includes(w)) score++
    if (score > bestScore) {
      best = qa
      bestScore = score
    }
  }
  if (best && bestScore >= 2) return best.a
  return (
    `I can answer questions about this project's data, models, and results — for example ` +
    `"why is the threshold so low?" or "which model wins, and by how much?". ` +
    `${note}`
  )
}

/** Offline mode is available even while an engine is still loading. */
export function offlineNote(status: EngineStatus): string {
  switch (status.phase) {
    case 'offline':
      return 'This browser has no usable WebGPU device, so I am in offline-knowledge mode — answering from the project facts, not a model. For full in-browser answers, Chrome, Safari, or Edge are the preferred browsers.'
    case 'loading':
      return 'The model is still loading; I am answering from the project facts in the meantime.'
    default:
      return ''
  }
}
