import { useEffect, useState } from 'react'

import ChatPanel from './components/ChatPanel'
import ExploreModal from './components/ExploreModal'
import Footer from './components/Footer'
import TopNav from './components/TopNav'
import Dataset from './sections/Dataset'
import Hero from './sections/Hero'
import ModelsComparison from './sections/ModelsComparison'
import Playground from './sections/Playground'
import ResearchQuestion from './sections/ResearchQuestion'
import Results from './sections/Results'
import { EXPLORE_AUTO_DELAY_MS, EXPLORE_SEEN_KEY } from './config'

export default function App() {
  const [exploreOpen, setExploreOpen] = useState(false)

  // Honor a deep link (#playground?persona=… etc.) on first load — the query
  // part belongs to the section, so strip it before looking up the anchor.
  useEffect(() => {
    const id = window.location.hash.slice(1).split('?')[0]
    if (!id) return
    const t = window.setTimeout(() => {
      document.getElementById(id)?.scrollIntoView({ block: 'start' })
    }, 50)
    return () => window.clearTimeout(t)
  }, [])

  // First visit: offer the two guided experiences once, briefly (plan §7.5).
  // Any close or choice records the visit in localStorage, so we never nag.
  useEffect(() => {
    let seen = true
    try {
      seen = localStorage.getItem(EXPLORE_SEEN_KEY) === '1'
    } catch {
      seen = true // storage unavailable (private mode) — do not interrupt
    }
    if (seen) return
    const t = window.setTimeout(() => setExploreOpen(true), EXPLORE_AUTO_DELAY_MS)
    return () => window.clearTimeout(t)
  }, [])

  const markSeen = () => {
    try {
      localStorage.setItem(EXPLORE_SEEN_KEY, '1')
    } catch {
      /* ignore — worst case the modal offers itself once next visit */
    }
  }

  const closeExplore = () => {
    setExploreOpen(false)
    markSeen()
  }

  const startTour = () => {
    setExploreOpen(false)
    markSeen()
    // Lazy: Shepherd + its CSS ship in a separate chunk.
    void import('./lib/tour').then((m) => m.startTour())
  }

  return (
    <>
      <a className="skip-link" href="#research-question">
        Skip to content
      </a>
      <TopNav onExplore={() => setExploreOpen(true)} />
      <main>
        <Hero onTakeTour={() => setExploreOpen(true)} />
        <ResearchQuestion />
        <Dataset />
        <ModelsComparison />
        <Results />
        <Playground />
      </main>
      <Footer />
      <ExploreModal open={exploreOpen} onClose={closeExplore} onTour={startTour} />
      <ChatPanel />
    </>
  )
}
