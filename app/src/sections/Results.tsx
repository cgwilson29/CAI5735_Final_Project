import { useEffect, useMemo, useState } from 'react'

import SectionShell from '../components/SectionShell'
import CiDotPlot from '../components/CiDotPlot'
import SubgroupHeatmap from '../components/SubgroupHeatmap'
import { loadAppData, type AppData } from '../data/appData'
import { speak, stopSpeaking, ttsSupported } from '../lib/tts'

/**
 * Results — the evidence (plan §13): the RQ answered with the verified
 * numbers, the honest CI comparison, the access-confounder check, the
 * subgroup robustness heatmap, the notebook's limitations, and a spoken
 * summary (Web Speech). All wording tracks the notebook's conclusion cell.
 */

const LIMITATIONS = [
  'Every predictor is self-reported in a telephone survey — measurement error and social-desirability bias are baked in. No model here is for individual diagnosis; only population-level screening triage.',
  'The data are cross-sectional (one year, 2015) and U.S.-only, so the learned rates will drift as the population and its risk profile change.',
  'The target bundles prediabetes with diagnosed diabetes — a modeling choice made by the dataset’s authors that simplifies the task but changes its clinical meaning.',
  'Survey non-response (respondents who skipped the question) is excluded from the file, which can bias the sample toward healthier or less-engaged adults.',
  'Health-care-access indicators are correlated with diagnosis as much as with disease; the sensitivity analysis below bounds but does not eliminate that confounding.',
]

export default function Results() {
  const [data, setData] = useState<AppData | null>(null)
  const [speaking, setSpeaking] = useState(false)

  useEffect(() => {
    let on = true
    loadAppData()
      .then((d) => on && setData(d))
      .catch(() => on && setData(null))
    return () => {
      on = false
    }
  }, [])

  const winner = data?.models.find((m) => m.name === data.winner)
  const canSpeak = ttsSupported()

  const summary = useMemo(() => {
    if (!data || !winner) return ''
    const w = winner
    return (
      `Answer to the research question. Self-reported lifestyle, health, and demographic ` +
      `indicators are informative predictors of diabetes or prediabetes in this CDC survey. ` +
      `${w.name} achieves the best discrimination, with an AUROC of ${w.auroc.toFixed(3)} ` +
      `on the held-out test set. At its recommended ${w.youden.threshold.toFixed(2)} ` +
      `decision threshold it reaches about ${Math.round(100 * w.youden.sensitivity)} percent ` +
      `sensitivity and ${Math.round(100 * w.youden.specificity)} percent specificity — a balance ` +
      `chosen by Youden's J, well above what the ${Math.round(100 * data.dataset.balance.positive_rate)} ` +
      `percent base rate alone would give. Dropping the three health-care-access indicators moves ` +
      `the AUROC by only ${data.access_sensitivity.delta.toFixed(3)}, so the signal comes from ` +
      `genuine risk factors. And discrimination holds up across sex and age subgroups.`
    )
  }, [data, winner])

  const onSpeak = () => {
    if (!summary) return
    if (speaking) {
      stopSpeaking(() => setSpeaking(false))
    } else {
      const ok = speak(summary, () => setSpeaking(false))
      setSpeaking(ok)
    }
  }

  return (
    <SectionShell
      id="results"
      eyebrow="04 · Results"
      title="Gradient Boosting wins — just barely"
      lede="The best classifier reaches AUROC 0.825 on the held-out test set; the honest story lives in the confidence intervals, and the threshold that makes it useful is lower than most people expect."
    >
      {data && winner ? (
        <>
          <div className="grid-2 results__top">
            <div className="card" id="tour-headline">
              <h3 className="card__title">The headline</h3>
              <div className="hero__stats" style={{ gap: '16px 40px' }}>
                <div>
                  <div className="stat__num">{winner.auroc.toFixed(3)}</div>
                  <div className="stat__label">
                    best AUROC — {winner.name} [{winner.auroc_ci[0].toFixed(3)} –{' '}
                    {winner.auroc_ci[1].toFixed(3)}]
                  </div>
                </div>
                <div>
                  <div className="stat__num">{winner.youden.threshold.toFixed(2)}</div>
                  <div className="stat__label">decision threshold by Youden&apos;s J</div>
                </div>
                <div>
                  <div className="stat__num">
                    {Math.round(100 * winner.youden.sensitivity)}% /{' '}
                    {Math.round(100 * winner.youden.specificity)}%
                  </div>
                  <div className="stat__label">sensitivity / specificity at {winner.youden.threshold.toFixed(2)}</div>
                </div>
              </div>
              <p>
                A {Math.round(100 * data.dataset.balance.positive_rate)}% base rate makes
                “always predict no diabetes” deceptively accurate — which is why the ranking goes
                by <strong>AUROC</strong>, not accuracy.
              </p>
              {canSpeak ? (
                <button type="button" className="btn btn--sm" onClick={onSpeak}>
                  {speaking ? '■ Stop' : '▶ Speak these results'}
                </button>
              ) : null}
            </div>

            <div className="card">
              <h3 className="card__title">Answering the research question</h3>
              <p>
                Self-reported lifestyle, health, and demographic indicators are informative
                predictors of diabetes or prediabetes in this CDC survey.{' '}
                <strong>{winner.name}</strong> achieves the best discrimination{' '}
                (<strong>AUROC = {winner.auroc.toFixed(3)}</strong> on the held-out test set) and, at
                its recommended <strong>{winner.youden.threshold.toFixed(2)}</strong> decision
                threshold, reaches roughly{' '}
                <strong>{Math.round(100 * winner.youden.sensitivity)}%</strong> sensitivity and{' '}
                <strong>{Math.round(100 * winner.youden.specificity)}%</strong> specificity — a
                balance chosen by Youden&apos;s J that is well above what the{' '}
                {Math.round(100 * data.dataset.balance.positive_rate)}% base rate alone would give.
                The access-confounder sensitivity analysis shows the signal is driven by genuine
                risk factors rather than by who gets seen by a doctor, and the model&apos;s
                discrimination holds up across sex and age subgroups.
              </p>
            </div>
          </div>

          <div className="grid-2">
            <div className="card">
              <h3 className="card__title">The honest comparison — bootstrap CIs</h3>
              <p>
                Five point estimates on one test set can flatter the wrong model: a 0.005 AUROC gap
                is within noise. Resampling the <strong>test rows</strong> (500×, fixed seed) puts
                95% intervals on each — the top two overlap, which is the honest reading.
              </p>
              <CiDotPlot models={data.models} />
            </div>

            <div className="card">
              <h3 className="card__title">Is it riding on *access*?</h3>
              <p>
                Three predictors — <code>CholCheck</code>, <code>AnyHealthcare</code>,{' '}
                <code>NoDocbcCost</code> — are markers of health-care access, and access is
                correlated with <em>getting diagnosed</em>. Retraining {winner.name} without them:
              </p>
              <div
                className="access__bars"
                role="img"
                aria-label={`AUROC ${data.access_sensitivity.auroc_full.toFixed(3)} with access features versus ${data.access_sensitivity.auroc_core.toFixed(3)} without them. Change ${data.access_sensitivity.delta.toFixed(3)}.`}
              >
                <div className="access__bar" style={{ width: '100%' }}>
                  <span>
                    full model · {data.access_sensitivity.auroc_full.toFixed(3)}
                  </span>
                </div>
                <div
                  className="access__bar access__bar--core"
                  style={{ width: `${100 * (data.access_sensitivity.auroc_core / data.access_sensitivity.auroc_full)}%` }}
                >
                  <span>
                    without access · {data.access_sensitivity.auroc_core.toFixed(3)}
                  </span>
                </div>
              </div>
              <p>
                AUROC moves {data.access_sensitivity.delta.toFixed(3)} — essentially
                unchanged — so the model&apos;s predictions are driven by genuine risk indicators
                (BMI, smoking, physical activity, self-rated health, …) rather than merely by who
                gets seen by a doctor. Reassuring for a <em>screening</em> use case, where those
                access items would not be actionable inputs.
              </p>
            </div>
          </div>

          <div className="grid-2">
            <div className="card">
              <h3 className="card__title">Robust across groups</h3>
              <SubgroupHeatmap cells={data.subgroups} />
            </div>
            <div className="card">
              <h3 className="card__title">Limitations, stated plainly</h3>
              <ol className="lim">
                {LIMITATIONS.map((l) => (
                  <li key={l.slice(0, 24)}>{l}</li>
                ))}
              </ol>
              <p className="lim__foot">
                None of these change the answer for <em>population screening triage</em>; they all
                matter the moment anyone reaches for individual diagnosis.
              </p>
            </div>
          </div>
        </>
      ) : (
        <div className="card">
          <span className="placeholder__title">Loading the canonical run…</span>
        </div>
      )}
    </SectionShell>
  )
}
