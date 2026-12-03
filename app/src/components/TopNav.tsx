import { useEffect, useState } from 'react'
import type { MouseEvent } from 'react'

export const SECTIONS = [
  { id: 'hero', label: 'Overview' },
  { id: 'research-question', label: 'Question' },
  { id: 'dataset', label: 'Dataset' },
  { id: 'models', label: 'Models' },
  { id: 'results', label: 'Results' },
  { id: 'playground', label: 'Playground' },
] as const

export type SectionId = (typeof SECTIONS)[number]['id']

/**
 * Sticky top navigation with scroll-spy (no router: GitHub Pages is a flat
 * static site, so a single scrolling page with anchor links avoids 404s).
 */
export default function TopNav({ onExplore }: { onExplore: () => void }) {
  const [active, setActive] = useState<SectionId>('hero')

  useEffect(() => {
    let raf = 0
    const onScroll = () => {
      cancelAnimationFrame(raf)
      raf = requestAnimationFrame(() => {
        // The section whose top has most recently passed above the nav.
        const y = window.scrollY + 120
        let current: SectionId = 'hero'
        for (const s of SECTIONS) {
          const el = document.getElementById(s.id)
          if (el && el.offsetTop <= y) current = s.id
        }
        // Pinned at the very bottom → highlight the last section.
        if (window.innerHeight + window.scrollY >= document.body.scrollHeight - 4) {
          current = 'playground'
        }
        setActive(current)
      })
    }
    onScroll()
    window.addEventListener('scroll', onScroll, { passive: true })
    window.addEventListener('resize', onScroll, { passive: true })
    return () => {
      cancelAnimationFrame(raf)
      window.removeEventListener('scroll', onScroll)
      window.removeEventListener('resize', onScroll)
    }
  }, [])

  const jump = (e: MouseEvent<HTMLAnchorElement>, id: SectionId) => {
    e.preventDefault()
    document.getElementById(id)?.scrollIntoView({ behavior: 'smooth', block: 'start' })
    window.history.replaceState(null, '', `#${id}`)
  }

  return (
    <nav className="topnav" aria-label="Sections">
      <div className="topnav__inner">
        <a className="topnav__brand" href="#hero" onClick={(e) => jump(e, 'hero')}>
          <img src="/favicon.svg" alt="" aria-hidden="true" />
          CAI&nbsp;5735 <small>· Final Project</small>
        </a>
        <div className="topnav__links">
          {SECTIONS.map((s) => (
            <a
              key={s.id}
              href={`#${s.id}`}
              className={`topnav__link${active === s.id ? ' is-active' : ''}`}
              aria-current={active === s.id ? 'true' : undefined}
              onClick={(e) => jump(e, s.id)}
            >
              {s.label}
            </a>
          ))}
        </div>
        <button className="btn btn--ghost btn--sm" type="button" onClick={onExplore} id="explore-btn">
          ✦ Explore
        </button>
      </div>
    </nav>
  )
}
