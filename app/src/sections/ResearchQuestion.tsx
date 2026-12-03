import SectionShell from '../components/SectionShell'

/**
 * Research question — the real, static prose (RQ verbatim from the notebook,
 * the problem it addresses, and the honest scope note).
 */
export default function ResearchQuestion() {
  return (
    <SectionShell
      id="research-question"
      eyebrow="01 · Research question"
      title="What a phone survey can tell us"
      lede="The question we answer, the problem behind it, and the honest limits of what a survey can measure."
    >
      <div className="grid-3">
        <div className="card" id="tour-rq">
          <h3 className="card__title">The question</h3>
          <blockquote className="quote">
            How accurately can self-reported lifestyle, health, and demographic indicators — high
            blood pressure, high cholesterol, BMI, smoking, physical activity, diet, health-care
            access, and perceived health — predict whether an adult surveyed by the CDC reports{' '}
            <strong>diabetes or prediabetes</strong> (rather than no diabetes)? And how do
            different classification algorithms compare on this task?
          </blockquote>
        </div>
        <div className="card">
          <h3 className="card__title">Why it matters</h3>
          <p>
            Roughly <strong>one in three U.S. adults</strong> has diabetes or prediabetes (CDC,
            2017). The condition is frequently asymptomatic for years while complications accrue,
            so early identification at population scale — not one exam at a time — is where a
            broad, inexpensive survey like BRFSS becomes a tool.
          </p>
          <p>
            If self-reported indicators carry real signal, they can help decide{' '}
            <strong>who deserves the more expensive next step</strong>: a blood test.
          </p>
        </div>
        <div className="card">
          <h3 className="card__title">Scope &amp; honesty</h3>
          <p>
            This is a <strong>screening-triage</strong> study, not a diagnostic one. Every
            predictor is self-reported over the phone (2015, U.S. adults), so the results
            describe <strong>who a model would flag for further testing</strong> — never who
            actually has diabetes.
          </p>
          <p>
            The notebook states the same limits, and so does every verdict this app shows.
          </p>
        </div>
      </div>
    </SectionShell>
  )
}
