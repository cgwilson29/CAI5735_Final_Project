import { useEffect, useRef, useState } from 'react'

import { base64ToBytes, f16ToFloat32 } from '../inference/math'
import { loadCloud, type CloudMeta } from '../data/cloud'

/**
 * Hero point cloud — three.js, lazy-loaded after first paint (plan §8.3/§12).
 *
 * 50,000 real respondents (BMI / GenHlth / Age, z-scored) colored by the
 * winner model's risk: cool blue at low risk, warm red at high. Auto-orbits,
 * drags to rotate with inertia, pauses off-screen / hidden tab, and degrades
 * to the CSS gradient (`.hero__bg`) on no-WebGL, coarse-pointer (mobile),
 * or a sustained frame-rate sag — the hero never hitches first paint.
 */

/**
 * Diverging risk ramp (theme token hues): low = cool blue (--safe),
 * mid = amber (--warn), high = warm red (--risk-strong). The amber middle
 * keeps mid-risk points a distinct hue instead of a blue-to-red purple wash.
 * A light gamma pushes the large low-risk mass toward the blue end.
 */
function rampFromTokens(): [number[], number[], number[]] {
  const s = getComputedStyle(document.documentElement)
  const read = (name: string, fb: string): number[] => {
    const h = (s.getPropertyValue(name).trim() || fb).replace('#', '')
    return [
      parseInt(h.slice(0, 2), 16) / 255,
      parseInt(h.slice(2, 4), 16) / 255,
      parseInt(h.slice(4, 6), 16) / 255,
    ]
  }
  return [read('--safe-deep', '#0ea5e9'), read('--warn', '#fbbf24'), read('--risk-strong', '#ef4444')]
}

let RAMP = rampFromTokens()

function riskColor(r: number, out: Float32Array, o: number): void {
  const [C_LOW, C_MID, C_HIGH] = RAMP
  const t = Math.pow(Math.min(1, Math.max(0, r)), 0.55)
  const a = t < 0.5 ? C_LOW : C_MID
  const b = t < 0.5 ? C_MID : C_HIGH
  const s = t < 0.5 ? t / 0.5 : (t - 0.5) / 0.5
  out[o + 0] = a[0] + (b[0] - a[0]) * s
  out[o + 1] = a[1] + (b[1] - a[1]) * s
  out[o + 2] = a[2] + (b[2] - a[2]) * s
}

function supportsWebGL(): boolean {
  try {
    const c = document.createElement('canvas')
    return !!(c.getContext('webgl2') || c.getContext('webgl'))
  } catch {
    return false
  }
}

export default function PointCloud() {
  const hostRef = useRef<HTMLDivElement | null>(null)
  const [live, setLive] = useState(false)
  const [riskModel, setRiskModel] = useState<string | null>(null)

  useEffect(() => {
    const hostEl = hostRef.current
    if (!hostEl) return
    const host = hostEl

    // Graceful-degradation gates (plan §12 + risk #5): mobile → no WebGL
    // context at all; no WebGL → nothing. The CSS gradient behind is the
    // fallback in both cases, so the hero simply looks cleaner, never broken.
    if (window.matchMedia('(pointer: coarse)').matches) return
    if (!supportsWebGL()) return
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches

    let disposed = false
    let degraded = false
    let raf = 0
    let paused = false
    let dragging = false
    let rotX = -0.1
    let rotY = 0.5
    let velY = 0
    let parX = 0
    let parY = 0
    let tParX = 0
    let tParY = 0
    let last = performance.now()
    let emaMs = 16
    let slowFrames = 0
    const cleanups: Array<() => void> = []

    const degrade = () => {
      if (degraded || disposed) return
      degraded = true
      if (raf) cancelAnimationFrame(raf)
      raf = 0
      setLive(false)
      setRiskModel(null)
      // The canvas element is torn down by `cleanups` on unmount only; here
      // we just stop rendering — the transparent canvas is invisible.
    }

    const kick = window.setTimeout(() => {
      void (async () => {
        try {
          const [THREE, meta] = await Promise.all([import('three'), loadCloud()])
          if (disposed || degraded) return
          build(THREE, meta)
        } catch (err) {
          console.warn('point cloud unavailable — using CSS hero', err)
          degrade()
        }
      })()
    }, 600)

    function build(THREE: typeof import('three'), meta: CloudMeta) {
      if (meta.dtype !== 'float16') throw new Error(`unexpected cloud dtype ${meta.dtype}`)
      const bytes = base64ToBytes(meta.data)
      if (bytes.byteLength !== meta.n * 8) throw new Error('cloud payload size mismatch')
      const u16 = new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 2)
      const vals = new Float32Array(u16.length)
      f16ToFloat32(u16, vals)

      const n = meta.n
      const pos = new Float32Array(n * 3)
      const col = new Float32Array(n * 3)
      const maxAbs = [0, 0, 0]
      for (let i = 0; i < n; i++) {
        const o = i * 4
        for (let a = 0; a < 3; a++) {
          const v = Math.abs(vals[o + a])
          if (v > maxAbs[a]) maxAbs[a] = v
        }
      }
      // Normalize each axis to unit extent, then apply a wide, slightly flat
      // aspect that suits the hero viewport.
      const aspect = [1.75, 1.05, 1.05]
      for (let i = 0; i < n; i++) {
        const o = i * 4
        pos[i * 3 + 0] = (vals[o] / maxAbs[0]) * aspect[0]
        pos[i * 3 + 1] = (vals[o + 1] / maxAbs[1]) * aspect[1]
        pos[i * 3 + 2] = (vals[o + 2] / maxAbs[2]) * aspect[2]
        riskColor(vals[o + 3], col, i * 3)
      }

      const geometry = new THREE.BufferGeometry()
      geometry.setAttribute('position', new THREE.BufferAttribute(pos, 3))
      const colAttr = new THREE.BufferAttribute(col, 3)
      geometry.setAttribute('color', colAttr)
      // Normal (not additive) blending: additive makes dense blue masses
      // self-bleach to white and swamps the warm risk colors. Higher opacity
      // than round 1 — the user wanted more pronounced color separation.
      const material = new THREE.PointsMaterial({
        size: 0.018,
        sizeAttenuation: true,
        vertexColors: true,
        transparent: true,
        opacity: 0.8,
        blending: THREE.NormalBlending,
        depthWrite: false,
      })
      const group = new THREE.Group()
      group.add(new THREE.Points(geometry, material))

      const scene = new THREE.Scene()
      scene.add(group)
      const camera = new THREE.PerspectiveCamera(55, 1, 0.1, 20)
      camera.position.z = 3.4

      const canvas = document.createElement('canvas')
      canvas.className = 'hero__cloud'
      canvas.setAttribute('aria-hidden', 'true')
      const renderer = new THREE.WebGLRenderer({
        canvas,
        antialias: false,
        alpha: true,
        powerPreference: 'high-performance',
      })
      renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
      host.appendChild(canvas)

      // Faint axis labels — crisp DOM spans projected from the 3D scene, so
      // they orbit with the cloud while staying camera-facing and legible.
      // Each label sits past a short tail line (cloud edge → label), so it is
      // clear which axis it names; both orbit with the cloud.
      const labelDefs: Array<[string, [number, number, number]]> = [
        ['BMI', [2.28, 0, 0]],
        ['GenHlth', [0, 1.62, 0]],
        ['Age', [0, 0, 1.62]],
      ]
      const labelEls = labelDefs.map(([name]) => {
        const el = document.createElement('span')
        el.className = 'hero__axis-label'
        el.textContent = name
        host.appendChild(el)
        return el
      })
      const tmpV = new THREE.Vector3()

      // Axis tail lines — faint, matching the label style (--text-dim @ .5).
      // Cloud edges: x 1.75, y/z 1.05 (the aspect extents).
      const tailMat = new THREE.LineBasicMaterial({
        color: new THREE.Color(
          getComputedStyle(document.documentElement).getPropertyValue('--text-dim').trim() || '#a7b1c9',
        ),
        transparent: true,
        opacity: 0.5,
      })
      const tails: Array<[number, number, number, number, number, number]> = [
        [1.75, 0, 0, 2.28, 0, 0],
        [0, 1.05, 0, 0, 1.62, 0],
        [0, 0, 1.05, 0, 0, 1.62],
      ]
      const tailGeos = tails.map(
        ([x0, y0, z0, x1, y1, z1]) =>
          new THREE.BufferGeometry().setFromPoints([
            new THREE.Vector3(x0, y0, z0),
            new THREE.Vector3(x1, y1, z1),
          ]),
      )
      for (const g of tailGeos) group.add(new THREE.Line(g, tailMat))

      // Re-skin on theme swap: recolor all points from the stored risk values
      // with the token ramp (theme-aware), and refresh the axis tail color.
      const onTheme = () => {
        RAMP = rampFromTokens()
        for (let i = 0; i < n; i++) riskColor(vals[i * 4 + 3], col, i * 3)
        colAttr.needsUpdate = true
        tailMat.color.set(
          getComputedStyle(document.documentElement).getPropertyValue('--text-dim').trim() || '#a7b1c9',
        )
      }
      window.addEventListener('app-theme', onTheme)
      cleanups.push(() => window.removeEventListener('app-theme', onTheme))

      const resize = () => {
        const w = host.clientWidth
        const h = host.clientHeight
        if (w === 0 || h === 0) return
        renderer.setSize(w, h, false)
        camera.aspect = w / h
        camera.updateProjectionMatrix()
        camera.updateMatrixWorld()
        camera.matrixWorldInverse.copy(camera.matrixWorld).invert()
      }
      resize()
      const ro = new ResizeObserver(resize)
      ro.observe(host)

      // Interaction: drag to rotate (with inertia); gentle parallax when idle.
      let px = 0
      let py = 0
      const onDown = (e: PointerEvent) => {
        dragging = true
        px = e.clientX
        py = e.clientY
        velY = 0
        try {
          canvas.setPointerCapture(e.pointerId)
        } catch {
          /* noop */
        }
      }
      const onMove = (e: PointerEvent) => {
        if (dragging) {
          const dx = e.clientX - px
          const dy = e.clientY - py
          px = e.clientX
          py = e.clientY
          rotY += dx * 0.0045
          rotX = Math.max(-0.85, Math.min(0.85, rotX - dy * 0.0035))
          velY = dx * 0.0045
        } else if (!reduced) {
          const rect = host.getBoundingClientRect()
          if (e.clientX >= rect.left && e.clientX <= rect.right && e.clientY >= rect.top && e.clientY <= rect.bottom) {
            tParY = ((e.clientX - rect.left) / rect.width - 0.5) * 0.14
            tParX = ((e.clientY - rect.top) / rect.height - 0.5) * 0.09
          } else {
            tParX = 0
            tParY = 0
          }
        }
      }
      const onUp = (e: PointerEvent) => {
        dragging = false
        try {
          canvas.releasePointerCapture(e.pointerId)
        } catch {
          /* noop */
        }
      }
      canvas.addEventListener('pointerdown', onDown)
      window.addEventListener('pointermove', onMove, { passive: true })
      window.addEventListener('pointerup', onUp)

      // Pause when off-screen or the tab is hidden (perf budget, §12).
      const io = new IntersectionObserver(
        (entries) => {
          paused = !entries.some((en) => en.isIntersecting)
        },
        { threshold: 0.02 },
      )
      io.observe(host)
      const onVis = () => {
        paused = document.hidden
      }
      document.addEventListener('visibilitychange', onVis)

      cleanups.push(() => {
        if (raf) cancelAnimationFrame(raf)
        ro.disconnect()
        io.disconnect()
        document.removeEventListener('visibilitychange', onVis)
        canvas.removeEventListener('pointerdown', onDown)
        window.removeEventListener('pointermove', onMove)
        window.removeEventListener('pointerup', onUp)
        geometry.dispose()
        material.dispose()
        tailMat.dispose()
        for (const g of tailGeos) g.dispose()
        renderer.dispose()
        canvas.remove()
        for (const el of labelEls) el.remove()
      })

      setLive(true)
      setRiskModel(meta.risk_model)

      last = performance.now()
      const tick = (now: number) => {
        raf = requestAnimationFrame(tick)
        const dt = Math.min(64, now - last)
        last = now
        if (paused || degraded) return
        // Frame-rate probe: sustained lag → degrade to the CSS hero (risk #5).
        emaMs = emaMs * 0.92 + dt * 0.08
        if (emaMs > 42) {
          if (++slowFrames > 120) {
            degrade()
            return
          }
        } else {
          slowFrames = 0
        }
        if (!reduced && !dragging) rotY += 0.00042 * dt // ~one turn per 30 s
        if (!dragging) {
          rotY += velY
          velY *= 0.93
        }
        if (!reduced) {
          parX += (tParX - parX) * 0.05
          parY += (tParY - parY) * 0.05
        }
        group.rotation.set(rotX + parX, rotY + parY, 0)
        group.updateMatrixWorld()
        // Project the axis labels into screen space (orbit with the cloud).
        for (let li = 0; li < labelDefs.length; li++) {
          const el = labelEls[li]
          tmpV.set(labelDefs[li][1][0], labelDefs[li][1][1], labelDefs[li][1][2])
            .applyMatrix4(group.matrixWorld)
            .project(camera)
          if (tmpV.z > 1) {
            el.style.opacity = '0'
            continue
          }
          const px = ((tmpV.x + 1) / 2) * host.clientWidth
          const py = ((1 - tmpV.y) / 2) * host.clientHeight
          el.style.transform = `translate(${px}px, ${py}px) translate(-50%, -50%)`
          el.style.opacity = '0.9'
        }
        renderer.render(scene, camera)
      }
      raf = requestAnimationFrame(tick)
    }

    return () => {
      disposed = true
      window.clearTimeout(kick)
      for (const fn of cleanups) fn()
    }
  }, [])

  return (
    <div ref={hostRef} className="hero__cloud-host" aria-hidden="true">
      {live && riskModel && (
        <span className="hero__hint">
          50,000 of 253,680 respondents · colored by {riskModel} risk · drag to rotate
        </span>
      )}
    </div>
  )
}
