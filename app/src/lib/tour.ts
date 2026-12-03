/**
 * Guided tour (plan §7B) — Shepherd 16, dynamically imported (JS + both CSS
 * files) so the initial bundle stays lean. Steps pin to element ids the
 * sections render; the modal overlay dims the page around the current target
 * and glides between steps (natively disabled under reduced motion).
 *
 * Steps resolve against the live DOM at start time: a target that is not in
 * the document yet falls back to `alt`, or is skipped — never a centered
 * ghost. Keyboard: ←/→ move, Esc exits.
 */

type Placement = 'top' | 'bottom' | 'left' | 'right'

interface StepSpec {
  /** id of the pinned element */
  target: string
  /** fallback id, used when `target` is absent from the DOM */
  alt?: string
  title: string
  text: string
  /** side the card sits on; Shepherd flips automatically when it overflows */
  on?: Placement
}

const STEPS: StepSpec[] = [
  {
    target: 'hero-title',
    title: 'Five models, one question',
    text: 'Can self-reported lifestyle and health data predict diabetes or prediabetes — and which classifier does it best? Every number on this page comes from a single verified notebook run (seed 42). Here is the page in sixty seconds.',
  },
  {
    target: 'tour-rq',
    title: 'The question — and its honest limits',
    text: 'The research question is stated up top, and so is its scope: this is a screening-triage study. The models decide who deserves a blood test — never who has diabetes.',
  },
  {
    target: 'tour-explorer',
    title: '21 predictors, ranked by signal',
    text: 'Each bar is a predictor’s association with the outcome; hover a row or bar to see what it measures. The strongest signals — BMI, smoking, self-rated health — mix binary indicators and ordinal variables.',
  },
  {
    target: 'tour-rail',
    on: 'right',
    title: 'Switch the models',
    text: 'Each chip is a classifier: logistic regression, decision tree, random forest, gradient boosting, k-NN. Toggle them on and off, or double-click to solo one, and every chart answers in real time. The winner wears a badge.',
  },
  {
    target: 'tour-threshold',
    on: 'right',
    title: 'The real lever is the threshold',
    text: 'A probability only means something once you choose where to flag. The default is the Youden-J optimum (≈ 0.14) — deliberately low, because with a 14% base rate the usual 0.50 cutoff would miss most real cases.',
  },
  {
    target: 'tour-sensspec',
    on: 'top',
    title: 'Watch the trade-off move',
    text: 'This chart redraws as the threshold moves: sensitivity and specificity trade off for every selected model. Drag the slider — or try the three presets.',
  },
  {
    target: 'tour-headline',
    title: 'The answer',
    text: 'Gradient boosting wins — just barely. AUROC 0.825, bootstrap confidence intervals that honestly overlap with logistic regression, and an access-confounder check showing the signal is genuine.',
  },
  {
    target: 'pg-form',
    title: 'Now you try it',
    text: 'Twenty-one inputs in four groups: conditions, lifestyle, care access, demographics. Move them and all five models answer live, entirely in your browser — nothing leaves this page.',
  },
  {
    target: 'pg-personas',
    title: 'Or start from a persona',
    text: 'Three one-click profiles: an older high-risk adult, a younger low-risk adult, and a real held-out respondent whose probability sits exactly on the threshold. Each becomes a shareable link.',
  },
  {
    target: 'chat-fab',
    alt: 'explore-btn',
    on: 'top',
    title: 'Ask anything',
    text: 'Curious about the data, the models, or any of the statistics? The built-in assistant answers in your own words — it runs entirely in your browser, and your messages never leave the page.',
  },
]

type TourLike = import('shepherd.js').Tour

/** The running tour, or null — startTour is a no-op while one is active. */
let active: TourLike | null = null

/**
 * Start the tour. `onDone` fires when it completes or is canceled (the
 * overlay closes and scroll restores either way).
 */
export async function startTour(onDone?: () => void): Promise<void> {
  if (active) return

  const [Shepherd, baseCss, themeCss] = await Promise.all([
    import('shepherd.js'),
    import('shepherd.js/dist/css/shepherd.css'),
    import('shepherd.js/dist/css/theme.css'),
  ])
  void baseCss
  void themeCss

  // Resolve pins against the live DOM (sections render after their data
  // loads; a missing target would otherwise center a ghost popup).
  const resolved: Array<StepSpec & { pin: string }> = []
  for (const s of STEPS) {
    const el = document.getElementById(s.target) ?? (s.alt ? document.getElementById(s.alt) : null)
    if (el?.id) resolved.push({ ...s, pin: el.id })
  }
  if (resolved.length === 0) {
    onDone?.()
    return
  }

  const tour = new Shepherd.Tour({
    useModalOverlay: true,
    exitOnEsc: true,
    keyboardNavigation: true,
    defaultStepOptions: {
      classes: 'cai-tour',
      cancelIcon: { enabled: true, label: 'End tour' },
      positionOptions: { padding: 10, offset: 8 },
      // Shepherd 16 scrolls the pinned target into view when a step shows;
      // center it (the sticky nav never covers it) and honor reduced motion.
      scrollTo: true,
      scrollToHandler: (el: HTMLElement) => {
        const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches
        el.scrollIntoView({ behavior: reduce ? 'auto' : 'smooth', block: 'center' })
      },
    },
  })

  resolved.forEach((s, i) => {
    const isLast = i === resolved.length - 1
    tour.addStep({
      id: `tour-step-${i}`,
      title: s.title,
      text: s.text,
      attachTo: { element: `#${s.pin}`, on: s.on ?? 'bottom' },
      buttons: [
        { text: 'Back', action: 'back', secondary: true },
        isLast ? { text: 'Done', action: 'complete' } : { text: 'Next', action: 'next' },
      ],
    })
  })

  const finish = () => {
    if (active !== tour) return
    active = null
    onDone?.()
  }
  tour.on('complete', finish)
  tour.on('cancel', finish)

  active = tour
  await tour.start()
}
