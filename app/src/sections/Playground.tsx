import SectionShell from '../components/SectionShell'

/**
 * Playground — describe a new respondent and watch all five models respond,
 * live, in the browser. The full experience (21-input form, one-click
 * personas, verdict cards, shareable URL, spoken verdict) lands at M5.
 */
export default function Playground() {
  return (
    <SectionShell
      id="playground"
      eyebrow="05 · Playground"
      title="Predict a new respondent"
      lede="Describe a person in 21 inputs — or pick a persona — and watch every model it, threshold in hand. All inference runs locally in your browser."
    >
      <div className="card placeholder" role="note">
        <span className="placeholder__title">
          Full playground — grouped form, one-click personas, live verdicts for all five models,
          shareable links, spoken verdict
        </span>
        <span className="placeholder__milestone">Arrives in M5</span>
      </div>
      <p style={{ color: 'var(--text-faint)', fontSize: 13, margin: 0 }}>
        In-browser model replicas; the notebook remains the source of truth for reported
        metrics. Screening triage only — never a diagnosis.
      </p>
    </SectionShell>
  )
}
