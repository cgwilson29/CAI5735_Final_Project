import SectionShell from '../components/SectionShell'

/**
 * Results — the verified headline ships as static stats now; the full
 * evidence (CI dot plots, subgroup robustness heatmap, access-confounder
 * check, limitations, spoken-results button) lands at M4.
 */
export default function Results() {
  return (
    <SectionShell
      id="results"
      eyebrow="04 · Results"
      title="Gradient Boosting wins — just barely"
      lede="The best classifier reaches AUROC 0.825 on the held-out test set; the honest story lives in the confidence intervals, and the threshold that makes it useful is lower than most people expect."
    >
      <div className="card">
        <h3 className="card__title">The headline</h3>
        <div className="hero__stats" style={{ marginTop: 8, gap: '16px 40px' }}>
          <div>
            <div className="stat__num">0.825</div>
            <div className="stat__label">best AUROC — GBM [0.820 – 0.830]</div>
          </div>
          <div>
            <div className="stat__num">0.14</div>
            <div className="stat__label">decision threshold by Youden&apos;s J</div>
          </div>
          <div>
            <div className="stat__num">77% / 73%</div>
            <div className="stat__label">sensitivity / specificity at 0.14</div>
          </div>
        </div>
        <p style={{ marginTop: 14 }}>
          A 13.9% base rate makes “always predict no diabetes” deceptively accurate — which is
          why the ranking goes by <strong>AUROC</strong>, not accuracy.
        </p>
      </div>
      <div className="card placeholder" role="note">
        <span className="placeholder__title">
          Full evidence — CI dot plot, sex × age robustness, access-confounder check,
          limitations
        </span>
        <span className="placeholder__milestone">Arrives in M4</span>
      </div>
    </SectionShell>
  )
}
