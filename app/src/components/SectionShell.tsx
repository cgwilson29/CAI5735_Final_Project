import type { ReactNode } from 'react'

/**
 * Shared section frame: eyebrow + heading + lede, then the body grid.
 * Every page section composes from this so the visual rhythm stays uniform.
 */
export default function SectionShell({
  id,
  eyebrow,
  title,
  lede,
  children,
}: {
  id: string
  eyebrow: string
  title: string
  lede?: string
  children: ReactNode
}) {
  return (
    <section id={id} className="section" aria-labelledby={`${id}-title`}>
      <div className="section__inner">
        <header className="section__head">
          <span className="eyebrow">{eyebrow}</span>
          <h2 id={`${id}-title`}>{title}</h2>
          {lede ? <p className="section__lede">{lede}</p> : null}
        </header>
        <div className="section__body">{children}</div>
      </div>
    </section>
  )
}
