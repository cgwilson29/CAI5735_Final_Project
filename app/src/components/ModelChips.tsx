import type { CSSProperties } from 'react'

import type { ModelMeta } from '../data/appData'

/**
 * The core anti-clutter control (plan §5): five toggle cards. Click to toggle
 * a model in/out of every chart; double-click (or press S) to *solo* it,
 * dimming the rest. Each card carries the AUROC + bootstrap-CI badge, so the
 * ranking is visible without opening a single chart.
 */
export default function ModelChips({
  models,
  selected,
  solo,
  winnerName,
  onToggle,
  onSolo,
}: {
  models: ModelMeta[]
  selected: Set<string>
  solo: string | null
  winnerName: string
  onToggle: (id: string) => void
  onSolo: (id: string | null) => void
}) {
  return (
    <div className="chips" role="group" aria-label="Toggle the models shown in every chart">
      {models.map((m) => {
        const on = selected.has(m.id)
        const dimmed = on && solo !== null && solo !== m.id
        const cls = ['chipcard', on ? 'chipcard--on' : '', dimmed ? 'chipcard--dim' : '']
          .filter(Boolean)
          .join(' ')
        return (
          <button
            key={m.id}
            type="button"
            className={cls}
            style={{ '--chip-accent': m.color } as CSSProperties}
            aria-pressed={on}
            onClick={() => onToggle(m.id)}
            onDoubleClick={() => onSolo(solo === m.id ? null : m.id)}
            onKeyDown={(e) => {
              if (e.key === 's' || e.key === 'S') {
                e.preventDefault()
                onSolo(solo === m.id ? null : m.id)
              }
            }}
          >
            <span className="chipcard__head">
              <span className="chipcard__dot" aria-hidden="true" />
              <span className="chipcard__name">{m.name}</span>
              {m.name === winnerName ? <span className="chipcard__badge">winner</span> : null}
            </span>
            <span className="chipcard__params">{m.params}</span>
            <span className="chipcard__score">
              AUROC {m.auroc.toFixed(3)}{' '}
              <span className="chipcard__ci">
                [{m.auroc_ci[0].toFixed(3)}–{m.auroc_ci[1].toFixed(3)}]
              </span>
            </span>
          </button>
        )
      })}
    </div>
  )
}
