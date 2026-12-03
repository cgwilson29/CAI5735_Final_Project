import { useEffect, useRef, useState, type RefObject } from 'react'

/**
 * ResizeObserver-backed element size for D3 charts. The chart renders into a
 * fixed-height wrapper; the hook reports the live pixel size so the SVG
 * re-layouts on resize without a resize listener per component.
 */
export function useSize<T extends HTMLElement>(): [
  RefObject<T | null>,
  { w: number; h: number },
] {
  const ref = useRef<T | null>(null)
  const [size, setSize] = useState({ w: 0, h: 0 })

  useEffect(() => {
    const el = ref.current
    if (!el) return
    const measure = () => setSize({ w: el.clientWidth, h: el.clientHeight })
    measure()
    const ro = new ResizeObserver(measure)
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  return [ref, size]
}
