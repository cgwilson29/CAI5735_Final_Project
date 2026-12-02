import SectionShell from '../components/SectionShell'

const MODELS = [
  { name: 'Logistic Regression', family: 'linear', color: 'var(--m-lr)' },
  { name: 'Decision Tree', family: 'tree · depth 3', color: 'var(--m-dt)' },
  { name: 'Random Forest', family: '300 trees · depth 6', color: 'var(--m-rf)' },
  { name: 'Gradient Boosting', family: '200 stumps · depth 2', color: 'var(--m-gbm)' },
  { name: 'k-Nearest Neighbors', family: 'k = 7', color: 'var(--m-knn)' },
] as const

/**
 * Models & comparison — the centerpiece. Static chip preview now; the live
 * comparison canvas (ROC overlay, sensitivity/specificity vs threshold,
 * confusion grids, CIs) lands at M4, plus the analysis-process pipeline
 * diagram ("how we evaluated / which is best").
 */
export default function ModelsComparison() {
  return (
    <SectionShell
      id="models"
      eyebrow="03 · Models & comparison"
      title="Five classifiers, one task"
      lede="The same honest 80/20 stratified split, five models across four algorithm families — and you switch them on and off, or drag the decision threshold, to see what changes."
    >
      <div className="chip-row" aria-label="The five models (static preview)">
        {MODELS.map((m) => (
          <span className="chip" key={m.name}>
            <span className="chip__dot" style={{ background: m.color }} aria-hidden="true" />
            {m.name} <span className="chip__family">{m.family}</span>
          </span>
        ))}
      </div>
      <div className="card placeholder" role="note">
        <span className="placeholder__title">
          Live comparison canvas — overlaid ROC curves, sensitivity &amp; specificity vs
          threshold, confusion-matrix grid, AUROC confidence intervals
        </span>
        <span className="placeholder__milestone">Arrives in M4</span>
      </div>
    </SectionShell>
  )
}
