import { useMemo } from 'react'

/**
 * Global decision-threshold control (plan §5 + §10.3). One slider drives every
 * chart on the canvas at once; the three *policy* presets turn the brief's
 * "justify the decision threshold" into a two-second interaction, each with a
 * one-line explanation of the error trade-off.
 */
export interface ThresholdPreset {
  id: string
  label: string
  value: number
  note: string
}

export function thresholdPresets(youden: number): ThresholdPreset[] {
  return [
    {
      id: 'screen',
      label: 'Screening-first',
      value: 0.08,
      note: 'A *missed* case costs more than a false alarm, so flag broadly — buy sensitivity.',
    },
    {
      id: 'balanced',
      label: 'Balanced (Youden)',
      value: youden,
      note: "Youden's J maximizes sensitivity + specificity − 1: the best balance of the two error types.",
    },
    {
      id: 'specific',
      label: 'Specificity-first',
      value: 0.5,
      note: 'The 0.50 default — fewer flags, fewer false alarms, but it misses most real cases.',
    },
  ]
}

export default function ThresholdSlider({
  value,
  onChange,
  youden,
  id,
}: {
  value: number
  onChange: (v: number) => void
  youden: number
  id?: string
}) {
  const presets = useMemo(() => thresholdPresets(youden), [youden])
  const active =
    presets.find((p) => Math.abs(p.value - value) < 0.004) ?? null

  return (
    <div className="thr" id={id}>
      <div className="thr__row">
        <label className="thr__label" htmlFor="thr-range">
          Decision threshold
        </label>
        <output className="thr__val" htmlFor="thr-range">
          {value.toFixed(3)}
        </output>
      </div>
      <input
        id="thr-range"
        className="thr__range"
        type="range"
        min={0.01}
        max={0.99}
        step={0.001}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        aria-valuetext={`Flag as positive when the model's probability is at least ${value.toFixed(
          3,
        )}`}
      />
      <div className="thr__presets" role="group" aria-label="Threshold presets">
        {presets.map((p) => (
          <button
            key={p.id}
            type="button"
            className={`thr__preset${active?.id === p.id ? ' thr__preset--on' : ''}`}
            aria-pressed={active?.id === p.id}
            onClick={() => onChange(p.value)}
          >
            {p.label}
          </button>
        ))}
      </div>
      <p className="thr__note" aria-live="polite">
        {active ? active.note : 'Free choice — anywhere between the two error types.'}
      </p>
    </div>
  )
}
