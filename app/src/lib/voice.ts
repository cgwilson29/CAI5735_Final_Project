/**
 * Microphone input for the chat (plan §7C) — Web Speech recognition with
 * interim results streaming into the input box; a final transcript is sent
 * automatically. Everything degrades silently where the API is absent.
 */

interface SRResultLike {
  isFinal: boolean
  [index: number]: { transcript: string }
}

interface SREventLike {
  results: ArrayLike<SRResultLike>
}

interface SRInstance {
  continuous: boolean
  interimResults: boolean
  lang: string
  onresult: ((e: SREventLike) => void) | null
  onerror: ((e: { error: string }) => void) | null
  onend: (() => void) | null
  start(): void
  stop(): void
}

type SRCtor = new () => SRInstance

function ctor(): SRCtor | null {
  if (typeof window === 'undefined') return null
  const w = window as Window & {
    SpeechRecognition?: SRCtor
    webkitSpeechRecognition?: SRCtor
  }
  return w.SpeechRecognition ?? w.webkitSpeechRecognition ?? null
}

export function recognitionSupported(): boolean {
  return ctor() != null
}

/**
 * Start dictation. `onInterim` fires with the running transcript (final +
 * interim concatenated); `onFinal` with the final transcript; `onEnd` when
 * the engine stops (always fires after a start). Returns false if the API
 * is unavailable or fails to start.
 */
export function startRecognition(
  onInterim: (text: string) => void,
  onFinal: (text: string) => void,
  onEnd: () => void,
): boolean {
  const C = ctor()
  if (!C) return false
  const rec = new C()
  rec.continuous = false
  rec.interimResults = true
  rec.lang = 'en-US'
  let finalText = ''
  rec.onresult = (e) => {
    let interim = ''
    for (let i = 0; i < e.results.length; i++) {
      const r = e.results[i]
      const t = r[0]?.transcript ?? ''
      if (r.isFinal) finalText += t
      else interim += t
    }
    onInterim((finalText + interim).trim())
  }
  rec.onerror = () => rec.stop()
  rec.onend = () => {
    if (finalText.trim()) onFinal(finalText.trim())
    onEnd()
  }
  try {
    rec.start()
    return true
  } catch {
    onEnd()
    return false
  }
}
