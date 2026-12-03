import { useEffect, useMemo, useRef, useState, type CSSProperties } from 'react'

import SectionShell from '../components/SectionShell'
import { loadAppData, type AppData, type FeatureMeta, type Persona } from '../data/appData'
import { loadModel, predict, verdict, type ModelBundle, type ModelId } from '../inference'
import { speak, stopSpeaking, ttsSupported } from '../lib/tts'

/**
 * Playground (plan §6): describe a new respondent in 21 inputs (grouped into
 * four role clusters) or pick a persona; every model answers live, entirely
 * in the browser (parity-verified replicas). A winner verdict card speaks the
 * result in plain language; the URL carries the profile + threshold, so any
 * share link reproduces exactly what the viewer sees.
 */

const ROLE_GROUPS: Array<{ role: FeatureMeta['role']; label: string }> = [
  { role: 'condition', label: 'Conditions & health status' },
  { role: 'lifestyle', label: 'Lifestyle' },
  { role: 'access', label: 'Health-care access' },
  { role: 'demographic', label: 'Demographics' },
]

/** Human labels for the small ordinal scales (the rest fall back to the data's `meaning`). */
const ORDI_LABEL: Record<string, string[]> = {
  GenHlth: ['Excellent', 'Very good', 'Good', 'Fair', 'Poor'],
}

function fmt(v: number): string {
  return v.toLocaleString('en-US')
}

/** Pack a profile (21 values, all ≤ 30) into a 21-byte base64 string. */
function encodeProfile(x: number[]): string {
  const bytes = new Uint8Array(x.length)
  for (let i = 0; i < x.length; i++) bytes[i] = Math.max(0, Math.min(255, Math.round(x[i])))
  let s = ''
  for (const b of bytes) s += String.fromCharCode(b)
  return btoa(s)
}

function decodeProfile(b64: string, len: number): number[] | null {
  try {
    const raw = atob(b64)
    if (raw.length !== len) return null
    const out: number[] = []
    for (let i = 0; i < len; i++) out.push(raw.charCodeAt(i))
    return out
  } catch {
    return null
  }
}

/** Defaults: the dataset's class-weighted mean per feature (a plausible "typical" adult). */
function defaultProfile(features: FeatureMeta[], positiveRate: number): number[] {
  return features.map((f) => {
    const mean = f.mean_no_diabetes * (1 - positiveRate) + f.mean_diabetes * positiveRate
    return f.max - f.min <= 1 ? (mean >= 0.5 ? 1 : 0) : Math.max(f.min, Math.min(f.max, Math.round(mean)))
  })
}

/* ---------------- feature input ---------------- */

function FeatureInput({ f, value, onChange }: { f: FeatureMeta; value: number; onChange: (v: number) => void }) {
  const isBinary = f.max - f.min <= 1
  if (isBinary) {
    return (
      <label className="fbin" htmlFor={`f-${f.name}`}>
        <button
          id={`f-${f.name}`}
          type="button"
          role="switch"
          aria-checked={value === 1}
          className={`fbin__sw${value === 1 ? ' fbin__sw--on' : ''}`}
          onClick={() => onChange(value === 1 ? 0 : 1)}
        >
          <span className="fbin__knob" aria-hidden="true" />
        </button>
        <span className="fbin__text">
          <span className="fbin__name">{f.name}</span>
          <span className="fbin__meaning">{f.meaning}</span>
        </span>
      </label>
    )
  }
  const labels = ORDI_LABEL[f.name]
  return (
    <label className="fnum" htmlFor={`f-${f.name}`}>
      <span className="fnum__head">
        <span className="fbin__name">{f.name}</span>
        <span className="fnum__val" aria-live="polite">
          {labels ? `${value} · ${labels[Math.round(value) - 1] ?? ''}` : value}
        </span>
      </span>
      <input
        id={`f-${f.name}`}
        className="fnum__range"
        type="range"
        min={f.min}
        max={f.max}
        step={1}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        aria-valuetext={`${f.name} = ${value}`}
      />
      <span className="fbin__meaning">{f.meaning}</span>
    </label>
  )
}

/* ---------------- main section ---------------- */

export default function Playground() {
  const [data, setData] = useState<AppData | null>(null)
  const [x, setX] = useState<number[] | null>(null)
  const [threshold, setThreshold] = useState(0.142)
  const [bundles, setBundles] = useState<Partial<Record<ModelId, ModelBundle>>>({})
  const [probs, setProbs] = useState<Partial<Record<ModelId, number>> | null>(null)
  const [copied, setCopied] = useState(false)
  const [speaking, setSpeaking] = useState(false)

  const formRef = useRef<HTMLDivElement | null>(null)
  const loadedRef = useRef(false)

  // App data (features metadata, personas, winner, KNN replica stats).
  useEffect(() => {
    let on = true
    loadAppData()
      .then((d) => {
        if (!on) return
        setData(d)
        setX(defaultProfile(d.features, d.dataset.balance.positive_rate))
        const w = d.models.find((m) => m.name === d.winner)
        if (w) setThreshold(w.youden.threshold)
      })
      .catch(() => on && setData(null))
    return () => {
      on = false
    }
  }, [])

  // Load the five model bundles when the playground scrolls into view
  // (KNN's 11 MB prototype blob is the reason this is lazy, not eager).
  // Deps [data]: the form only mounts once the data has arrived — on first
  // mount the form ref is null, so a deps-less effect would never arm the
  // observer and the section would sit on "loading" forever.
  useEffect(() => {
    const el = formRef.current
    if (!data || !el || loadedRef.current) return
    let cancelled = false
    const io = new IntersectionObserver(
      (entries) => {
        if (!entries.some((e) => e.isIntersecting)) return
        io.disconnect()
        loadedRef.current = true
        // Progressive: each model appears as soon as ITS bundle arrives —
        // the four small ones in milliseconds; the 11 MB k-NN is the long
        // pole and fills in when it lands.
        for (const m of data.models) {
          void loadModel(m.id as ModelId)
            .then((b) => {
              if (!cancelled) setBundles((prev) => ({ ...prev, [m.id]: b }))
            })
            .catch(() => {
              /* that model's bar stays "…" — replicas footnote covers it */
            })
        }
      },
      { rootMargin: '400px' },
    )
    io.observe(el)
    return () => {
      cancelled = true
      io.disconnect()
    }
  }, [data])

  // URL share state: #playground?persona=<id> or #playground?pr=<b64 profile>&t=<threshold>.
  // Precedence: persona link > custom profile (pr) > threshold (t).
  useEffect(() => {
    if (!data) return
    const apply = () => {
      const h = window.location.hash
      if (!h.includes('#playground') || !h.includes('?')) return
      const q = new URLSearchParams(h.slice(h.indexOf('?') + 1))
      const pid = q.get('persona')
      if (pid) {
        const p = data.personas.find((p) => p.id === pid)
        if (p) setX([...p.x])
      } else {
        const pr = q.get('pr')
        if (pr) {
          const px = decodeProfile(pr, data.features.length)
          if (px) setX(px)
        }
      }
      const t = q.get('t')
      if (t) {
        const tv = Number(t)
        if (Number.isFinite(tv) && tv >= 0.01 && tv <= 0.99) setThreshold(tv)
      }
    }
    apply()
    window.addEventListener('hashchange', apply)
    return () => window.removeEventListener('hashchange', apply)
  }, [data])

  // Live predictions: recompute for every loaded model when the profile or
  // models change (debounced — slider drags fire fast; all five replicas run
  // in a few ms, KNN replica included).
  const xRef = useRef(x)
  xRef.current = x
  useEffect(() => {
    if (!x) return
    const t = window.setTimeout(() => {
      const out: Partial<Record<ModelId, number>> = {}
      for (const b of Object.values(bundles)) if (b) out[b.id] = predict(b, x)
      setProbs(out)
    }, 90)
    return () => window.clearTimeout(t)
  }, [bundles, x])

  const loadedCount = Object.keys(bundles).length
  const winner = data?.models.find((m) => m.name === data.winner)
  const winnerId: ModelId = (winner?.id as ModelId | undefined) ?? 'boost'
  const pWin = probs?.[winnerId]

  // Verdict sentence (also the spoken script).
  const verdictText = useMemo(() => {
    if (pWin == null) return ''
    const flagged = verdict(pWin, threshold) === 1
    const lr = probs?.['logistic']
    const lrFlag = lr != null ? verdict(lr, 0.5) : null
    return (
      `${winner?.name ?? 'The best model'} puts this profile at ${(100 * pWin).toFixed(1)} percent ` +
      `probability. At the ${threshold.toFixed(2)} decision threshold it is ` +
      (flagged
        ? `flagged for further testing. `
        : `not flagged at this threshold. `) +
      (lrFlag != null
        ? `For comparison, logistic regression at the 0.50 default ` +
          (lrFlag === 1
            ? `would flag it (P ${(100 * lr!).toFixed(1)} percent) — the lower Youden threshold is what makes the screen useful.`
            : `would not (P ${(100 * lr!).toFixed(1)} percent).`)
        : '')
    )
  }, [pWin, threshold, probs, winner])

  const shareUrl = () => {
    const base = window.location.href.split('#')[0]
    const t = `#playground?${x ? `pr=${encodeProfile(x)}&` : ''}t=${threshold.toFixed(3)}`
    return base + t
  }

  const onShare = async () => {
    try {
      await navigator.clipboard.writeText(shareUrl())
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1800)
    } catch {
      /* clipboard unavailable (permissions) — the URL bar still has it */
      window.location.hash = shareUrl().slice(window.location.href.split('#')[0].length)
    }
  }

  const onSpeak = () => {
    if (!verdictText) return
    if (speaking) {
      stopSpeaking(() => setSpeaking(false))
    } else {
      setSpeaking(speak(verdictText, () => setSpeaking(false)))
    }
  }

  const shareUrlPersona = (id: string) => {
    const base = window.location.href.split('#')[0]
    return `${base}#playground?persona=${id}&t=${threshold.toFixed(3)}`
  }

  const applyPersona = (p: Persona) => {
    setX([...p.x])
    window.history.replaceState(null, '', shareUrlPersona(p.id))
  }

  const onReset = () => {
    if (!data) return
    setX(defaultProfile(data.features, data.dataset.balance.positive_rate))
    window.history.replaceState(null, '', window.location.href.split('#')[0] + '#playground')
  }

  const canSpeak = ttsSupported()

  return (
    <SectionShell
      id="playground"
      eyebrow="05 · Playground"
      title="Predict a new respondent"
      lede="Describe a person in 21 inputs — or pick a persona — and watch every model answer, live, in your browser. Nothing leaves this page."
    >
      {data && x ? (
        <div className="pg">
          <div className="pg__form card" ref={formRef} id="pg-form">
            <div className="pg__formhead">
              <h3 className="card__title">Describe a respondent</h3>
              <button type="button" className="btn btn--ghost btn--sm" onClick={onReset}>
                Reset to typical
              </button>
            </div>

            <div id="pg-personas" className="pg__personas" role="group" aria-label="One-click personas">
              {data.personas.map((p) => (
                <button key={p.id} type="button" className="persona" onClick={() => applyPersona(p)}>
                  {p.name}
                </button>
              ))}
            </div>

            {ROLE_GROUPS.map((g) => {
              const feats = data.features.map((f, i) => ({ f, i })).filter(({ f }) => f.role === g.role)
              if (feats.length === 0) return null
              return (
                <fieldset key={g.role} className="pg__group">
                  <legend className="pg__grouplabel">{g.label}</legend>
                  <div className="pg__inputs">
                    {feats.map(({ f, i }) => (
                      <FeatureInput
                        key={f.name}
                        f={f}
                        value={x[i]}
                        onChange={(v) => {
                          const next = [...x]
                          next[i] = v
                          setX(next)
                        }}
                      />
                    ))}
                  </div>
                </fieldset>
              )
            })}
          </div>

          <div className="pg__out">
            <div className="card pg__thr">
              <div className="thr__row">
                <label className="thr__label" htmlFor="pg-thr">
                  Decision threshold
                </label>
                <output className="thr__val" htmlFor="pg-thr">
                  {threshold.toFixed(3)}
                </output>
              </div>
              <input
                id="pg-thr"
                className="thr__range"
                type="range"
                min={0.01}
                max={0.99}
                step={0.001}
                value={threshold}
                onChange={(e) => setThreshold(Number(e.target.value))}
              />
            </div>

            <div className="card">
              <h3 className="card__title">What the models say</h3>
              {loadedCount === 0 ? (
                <p className="pg__loading" role="status">
                  Loading the five model replicas in your browser… (the k-NN
                  replica is 11 MB — the others fill in as they arrive)
                </p>
              ) : (
                <div className="pg__models" role="list" aria-label="Live predictions for each model">
                  {data.models.map((m) => {
                    const p = probs?.[m.id as ModelId]
                    const flagged = p != null ? verdict(p, threshold) === 1 : null
                    return (
                      <div key={m.id} className="pg__model" role="listitem" style={{ '--chip-accent': m.color } as CSSProperties}>
                        <span className="pg__mname">
                          {m.name}
                          {m.id === winnerId ? <span className="chipcard__badge">winner</span> : null}
                        </span>
                        <span className="pg__bar" aria-hidden="true">
                          <span
                            className="pg__barfill"
                            style={{ width: `${(p ?? 0) * 100}%`, background: flagged ? 'var(--risk)' : 'var(--safe)' }}
                          />
                          <span className="pg__barthr" style={{ left: `${threshold * 100}%` }} />
                        </span>
                        <span className="pg__pval" aria-live="polite">
                          {p != null ? (
                            <>
                              P {(100 * p).toFixed(1)}%
                              <span className={`pg__verdict${flagged ? ' pg__verdict--flag' : ''}`}>
                                {flagged ? 'flagged' : 'not flagged'}
                              </span>
                            </>
                          ) : (
                            '…'
                          )}
                        </span>
                      </div>
                    )
                  })}
                </div>
              )}

              {loadedCount < data.models.length ? (
                <p className="pg__loading" role="status">
                  {loadedCount} of {data.models.length} replicas loaded — the k-NN replica is 11 MB
                </p>
              ) : null}

              {winner && pWin != null && (
                <div className="pg__verdictcard" aria-live="polite">
                  <p>{verdictText}</p>
                  <div className="pg__actions">
                    <button type="button" className="btn btn--ghost btn--sm" onClick={onShare}>
                      {copied ? '✓ Link copied' : 'Copy share link'}
                    </button>
                    {canSpeak ? (
                      <button type="button" className="btn btn--ghost btn--sm" onClick={onSpeak}>
                        {speaking ? '■ Stop' : '▶ Speak verdict'}
                      </button>
                    ) : null}
                  </div>
                </div>
              )}
            </div>

            <p className="pg__footnote">
              In-browser replicas: the four non-k-NN models are exact copies of the notebook&apos;s; the
              k-NN is a lightweight replica over {fmt(data.knn_replica.n_prototypes)} of the{' '}
              {fmt(data.dataset.n_train)} training respondents (
              {(100 * (data.knn_replica.n_prototypes / data.dataset.n_train)).toFixed(1)}% coverage — its
              verdicts agree with the full-data model{' '}
              {(100 * (data.knn_replica.verdict_agreement_at_0_5 ?? 1)).toFixed(1)}% of the time at 0.50).
              The notebook remains the source of truth for reported metrics. Screening triage only —
              never a diagnosis.
            </p>
          </div>
        </div>
      ) : (
        <div className="card">
          <span className="placeholder__title">Loading the playground…</span>
        </div>
      )}
    </SectionShell>
  )
}
