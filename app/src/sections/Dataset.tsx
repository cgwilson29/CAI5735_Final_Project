import SectionShell from '../components/SectionShell'

/**
 * Dataset — provenance is static and required by the brief, so it ships now;
 * the interactive feature explorer (correlation bars, role chips, the 86/14
 * imbalance story) lands at M3.
 */
export default function Dataset() {
  return (
    <SectionShell
      id="dataset"
      eyebrow="02 · Dataset"
      title="CDC BRFSS 2015"
      lede="253,680 U.S. adults, 21 predictors, one binary target — and no missing values."
    >
      <div className="card">
        <h3 className="card__title">Where it came from</h3>
        <p>
          <strong>CDC Diabetes Health Indicators</strong>, UCI Machine Learning Repository{' '}
          <a href="https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators" target="_blank" rel="noreferrer">
            dataset #891
          </a>{' '}
          (<a href="https://doi.org/10.24432/C53919" target="_blank" rel="noreferrer">
            doi:10.24432/C53919
          </a>
          , CC-BY 4.0). The raw survey: the CDC's Behavioral Risk Factor Surveillance System
          (BRFSS) 2015 cycle — telephone interviews with U.S. adults.
        </p>
        <p>
          <strong>Target:</strong> <code>Diabetes_binary</code> — 0 = no diabetes, 1 =
          prediabetes or diabetes (collapsed from BRFSS's four-level question by the dataset's
          authors). <strong>21 predictors:</strong> 14 binary lifestyle/health indicators plus 7
          ordinal demographic &amp; health-status variables (age category, education, income,
          general health, poor-health days, BMI, and one more).
        </p>
      </div>
      <div className="card placeholder" role="note">
        <span className="placeholder__title">
          Interactive feature explorer — correlation bars, feature roles, and the 86/14 class
          imbalance story
        </span>
        <span className="placeholder__milestone">Arrives in M3</span>
      </div>
    </SectionShell>
  )
}
