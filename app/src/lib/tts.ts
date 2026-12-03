/**
 * Minimal Web Speech helper (plan §9.4): speaks a short summary of results or
 * a playground verdict. The M5 chatbot will reuse `speak` for its answers.
 * Hidden everywhere `speechSynthesis` is absent.
 */

let active: SpeechSynthesisUtterance | null = null

export function ttsSupported(): boolean {
  return typeof window !== 'undefined' && 'speechSynthesis' in window
}

/** Speak `text`; cancels any speech in flight. Returns false if unsupported. */
export function speak(
  text: string,
  onDone?: () => void,
  opts?: { rate?: number; pitch?: number },
): boolean {
  if (!ttsSupported()) return false
  const u = new SpeechSynthesisUtterance(text)
  u.rate = opts?.rate ?? 1
  u.pitch = opts?.pitch ?? 1
  // Canceled utterances also fire onend/onerror on some engines — only clear
  // the slot when it is still ours.
  u.onend = () => {
    if (active === u) active = null
    onDone?.()
  }
  u.onerror = () => {
    if (active === u) active = null
    onDone?.()
  }
  window.speechSynthesis.cancel()
  active = u
  window.speechSynthesis.speak(u)
  return true
}

export function stopSpeaking(onDone?: () => void): void {
  if (!ttsSupported()) {
    onDone?.()
    return
  }
  window.speechSynthesis.cancel()
  active = null
  onDone?.()
}
