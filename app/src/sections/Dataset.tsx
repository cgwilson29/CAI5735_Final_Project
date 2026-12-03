import { useEffect, useState } from 'react'

import SectionShell from '../components/SectionShell'
import FeatureExplorer from '../components/FeatureExplorer'
import { loadAppData, type AppData } from '../data/appData'

/**
 * Dataset — provenance (required by the brief), the class-imbalance story,
 * and the interactive 21-feature explorer. All numbers from app-data.json
 * (the canonical seed-42 run); wording mirrors the notebook's EDA cells.
 */

function fmt(v: number): string {
  return v.toLocaleString('en-US')
}

function BalanceCard({ balance, n }: { balance: AppData['dataset']['balance']; n: number }) {
  const pctPos = (100 * balance.diabetes_or_prediabetes) / n
  return (
    <div className="card">
      <h3 className="card__title">Class balance — and why it matters</h3>
      <div
        className="balance__bar"
        role="img"
        aria-label={`Class balance: ${fmt(balance.no_diabetes)} respondents (${(100 - pctPos).toFixed(1)}%) with no diabetes, ${fmt(balance.diabetes_or_prediabetes)} (${pctPos.toFixed(1)}%) with diabetes or prediabetes.`}
      >
        <span className="balance__seg balance__seg--safe" style={{ width: `${100 - pctPos}%` }}>
          <span className="balance__seglabel">{(100 - pctPos).toFixed(1)}%</span>
        </span>
        <span className="balance__seg balance__seg--risk" style={{ width: `${pctPos}%` }} />
      </div>
      <div className="balance__legend">
        <span>
          <i className="dot dot--safe" /> No diabetes · {fmt(balance.no_diabetes)}
        </span>
        <span>
          <i className="dot dot--risk" /> Diabetes / prediabetes · {fmt(balance.diabetes_or_prediabetes)}
        </span>
      </div>
      <p>
        Only <strong>{pctPos.toFixed(1)}%</strong> of respondents have diabetes or prediabetes, so a model
        that always answers “no diabetes” would be right about{' '}
        <strong>{(100 - pctPos).toFixed(1)}%</strong> of the time for doing nothing. Accuracy alone is
        therefore a misleading headline, which is why we report sensitivity, specificity, and AUROC
        alongside it — and why the optimal decision threshold lands well away from 0.50.
      </p>
    </div>
  )
}

export default function Dataset() {
  const [data, setData] = useState<AppData | null>(null)

  useEffect(() => {
    let on = true
    loadAppData()
      .then((d) => {
        if (on) setData(d)
      })
      .catch(() => {
        /* without app-data.json the provenance card still stands; the explorer shows a note */
      })
    return () => {
      on = false
    }
  }, [])

  const ds = data?.dataset
  const sp = data?.split

  return (
    <SectionShell
      id="dataset"
      eyebrow="02 · Dataset"
      title="CDC BRFSS 2015"
      lede="253,680 U.S. adults, 21 predictors, one binary target — and no missing values."
    >
      {ds && (
        <dl className="dataset__stats" aria-label="Dataset facts">
          <div>
            <dt>Respondents</dt>
            <dd>{fmt(ds.n)} U.S. adults</dd>
          </div>
          <div>
            <dt>Variables</dt>
            <dd>
              {ds.n_variables} (ID + target + {ds.n_variables - 2} predictors)
            </dd>
          </div>
          <div>
            <dt>Missing values</dt>
            <dd>{ds.missing} — none</dd>
          </div>
          {sp && (
            <div>
              <dt>Split</dt>
              <dd>
                {fmt(ds.n_train)} / {fmt(ds.n_test)} train / test · stratified · seed {sp.seed}
              </dd>
            </div>
          )}
        </dl>
      )}

      <div className="grid-2">
        <div className="card">
          <h3 className="card__title">Where it came from</h3>
          <p>
            <strong>CDC Diabetes Health Indicators</strong>, UCI Machine Learning Repository{' '}
            <a
              href="https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators"
              target="_blank"
              rel="noreferrer"
            >
              dataset #891
            </a>{' '}
            (<a href="https://doi.org/10.24432/C53919" target="_blank" rel="noreferrer">
              doi:10.24432/C53919
            </a>
            , CC-BY 4.0). The raw survey: the CDC’s Behavioral Risk Factor Surveillance System (BRFSS)
            2015 cycle — telephone interviews with U.S. adults.
          </p>
          <p>
            <strong>Target:</strong> <code>Diabetes_binary</code> — 0 = no diabetes, 1 = prediabetes or
            diabetes (collapsed from BRFSS’s four-level question by the dataset’s authors).{' '}
            <strong>21 predictors:</strong> 14 binary lifestyle/health indicators plus 7 ordinal
            demographic &amp; health-status variables (BMI, self-rated health, poor mental- and
            physical-health days, age category, education, income). Every value is self-reported — a
            limitation the notebook returns to in its conclusion.
          </p>
        </div>

        {ds ? (
          <BalanceCard balance={ds.balance} n={ds.n} />
        ) : (
          <div className="card placeholder" role="note">
            <span className="placeholder__title">Class balance</span>
            <span className="placeholder__milestone">loading…</span>
          </div>
        )}
      </div>

      {data ? (
        <FeatureExplorer data={data} />
      ) : (
        <div className="card placeholder" role="note">
          <span className="placeholder__title">Interactive feature explorer</span>
          <span className="placeholder__milestone">loading…</span>
        </div>
      )}
    </SectionShell>
  )
}
