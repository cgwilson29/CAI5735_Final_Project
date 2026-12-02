import { useEffect, useState } from 'react'

import ExploreModal from './components/ExploreModal'
import Footer from './components/Footer'
import TopNav from './components/TopNav'
import Dataset from './sections/Dataset'
import Hero from './sections/Hero'
import ModelsComparison from './sections/ModelsComparison'
import Playground from './sections/Playground'
import ResearchQuestion from './sections/ResearchQuestion'
import Results from './sections/Results'

export default function App() {
  const [exploreOpen, setExploreOpen] = useState(false)

  // Honor a deep link (#playground etc.) on first load.
  useEffect(() => {
    const id = window.location.hash.slice(1)
    if (!id) return
    const t = window.setTimeout(() => {
      document.getElementById(id)?.scrollIntoView({ block: 'start' })
    }, 50)
    return () => window.clearTimeout(t)
  }, [])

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
      <ExploreModal open={exploreOpen} onClose={() => setExploreOpen(false)} />
    </>
  )
}
