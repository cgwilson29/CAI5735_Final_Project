import { useEffect, useRef, useState } from 'react'

import { speak, stopSpeaking, ttsSupported } from '../lib/tts'
import {
  ENGINE_MODE_KEY,
  LOAD_BUDGET_SECONDS,
  MODELS,
  bootEngine,
  buildSystemPrompt,
  engineChat,
  offlineAnswer,
  offlineNote,
  targetFor,
  webgpuAvailable,
  type ChatMessage,
  type EngineMode,
  type EngineStatus,
  type LoadProgress,
  type ModelKey,
} from '../lib/webllm'
import { recognitionSupported, startRecognition } from '../lib/voice'
import type { MLCEngine } from '@mlc-ai/web-llm'

/**
 * In-browser assistant “Islet” (plan §7C): a floating button opens a slide-over
 * panel. Answers come from a WebLLM engine running on WebGPU (3B default,
 * auto-fallback to 1.5B when the load would exceed 20 s), or — while it
 * loads, and on browsers without WebGPU — from an offline knowledge base
 * built over the verified project facts. Text or voice input; spoken
 * replies on request. The WebLLM module is imported only on first open.
 */

interface Msg {
  id: number
  role: 'user' | 'assistant' | 'system'
  content: string
  note?: string
  pending?: boolean
}

const MODE_OPTIONS: Array<{ value: EngineMode; label: string }> = [
  { value: 'auto', label: 'Auto' },
  { value: 'llama-3b', label: '3B' },
  { value: 'qwen-1.5b', label: '1.5B' },
]

function statusLabel(status: EngineStatus, mode: EngineMode): string {
  switch (status.phase) {
    case 'idle':
      return ''
    case 'loading':
      return `Loading ${MODELS[status.primary].label}${mode === 'auto' ? ' (auto)' : ''}…`
    case 'ready':
      return `In-browser: ${MODELS[status.serving].label}${status.loading.length ? ' · more loading' : ''}`
    case 'offline':
      return 'Offline knowledge mode'
    case 'error':
      return status.message
  }
}

export default function ChatPanel() {
  const [open, setOpen] = useState(false)
  const [mode, setMode] = useState<EngineMode>(() => {
    try {
      const v = localStorage.getItem(ENGINE_MODE_KEY)
      return v === 'llama-3b' || v === 'qwen-1.5b' ? v : 'auto'
    } catch {
      return 'auto'
    }
  })
  const [status, setStatus] = useState<EngineStatus>({ phase: 'idle' })
  const [progress, setProgress] = useState<Partial<Record<ModelKey, LoadProgress>>>({})
  const [messages, setMessages] = useState<Msg[]>([])
  const [input, setInput] = useState('')
  const [listening, setListening] = useState(false)
  const [speakOn, setSpeakOn] = useState(false)

  const openRef = useRef(open)
  openRef.current = open
  const modeRef = useRef(mode)
  const statusRef = useRef(status)
  statusRef.current = status
  const speakOnRef = useRef(speakOn)
  speakOnRef.current = speakOn

  const bootStarted = useRef(false)
  const engines = useRef<Record<ModelKey, MLCEngine | null>>({ 'llama-3b': null, 'qwen-1.5b': null })
  const loading = useRef<Set<ModelKey>>(new Set())
  const serving = useRef<ModelKey | null>(null)
  const gateFired = useRef(false)
  const digest = useRef<string | null>(null)
  const history = useRef<ChatMessage[]>([])
  const idSeq = useRef(0)
  const abort = useRef<AbortController | null>(null)
  const listRef = useRef<HTMLDivElement | null>(null)
  const inputRef = useRef<HTMLInputElement | null>(null)

  /* ---------------- helpers ---------------- */

  const push = (m: Omit<Msg, 'id'>) =>
    setMessages((ms) => [...ms, { id: idSeq.current++, ...m }])
  const patch = (id: number, p: Partial<Msg>) =>
    setMessages((ms) => ms.map((m) => (m.id === id ? { ...m, ...p } : m)))

  const pushSystem = (text: string) => push({ role: 'system', content: text })

  /* ---------------- engine orchestration ---------------- */

  const onModelProgress = (key: ModelKey, p: LoadProgress) => {
    setProgress((prev) => ({ ...prev, [key]: p }))
    // Auto-mode 20 s gate: projected TOTAL = elapsed + remaining.
    if (modeRef.current === 'auto' && key === 'llama-3b' && !gateFired.current) {
      if (p.elapsedSec > 1 && p.elapsedSec + p.etaSec > LOAD_BUDGET_SECONDS) {
        gateFired.current = true
        pushSystem(
          `Your connection is slow — the 3B model would take more than ${LOAD_BUDGET_SECONDS} s. ` +
            `I am serving the smaller 1.5B model in the meantime; the 3B keeps loading and will ` +
            `take over for new replies when it finishes.`,
        )
        ensureLoading('qwen-1.5b')
      }
    }
  }

  const onEngineReady = (key: ModelKey) => {
    const prev = serving.current
    if (!prev) {
      serving.current = key
      setStatus({ phase: 'ready', serving: key, loading: [...loading.current] })
      pushSystem(`${MODELS[key].label} is loaded — ask me anything about the project.`)
    } else if (prev !== key) {
      // A second engine finished in the background.
      if (key === 'llama-3b' && prev === 'qwen-1.5b' && modeRef.current === 'auto') {
        serving.current = key
        setStatus({ phase: 'ready', serving: key, loading: [...loading.current] })
        pushSystem('The 3B model finished loading — new replies use the full model.')
      } else {
        setStatus({ phase: 'ready', serving: prev, loading: [...loading.current] })
      }
    }
  }

  const ensureLoading = (key: ModelKey) => {
    if (serving.current === key || engines.current[key] || loading.current.has(key)) return
    loading.current.add(key)
    setStatus((s) => (s.phase === 'loading' ? { ...s, primary: key } : s))
    void bootEngine(key, (p) => onModelProgress(key, p))
      .then((engine) => {
        loading.current.delete(key)
        engines.current[key] = engine
        onEngineReady(key)
      })
      .catch((err: unknown) => {
        loading.current.delete(key)
        // Never fail silently again: name the failure (console + in-chat note).
        const detail = err instanceof Error ? err.message : String(err)
        console.error(`[chat] ${MODELS[key].label} failed to load:`, err)
        if (serving.current == null) {
          setStatus({ phase: 'offline' })
          pushSystem(
            `The model could not be loaded${detail ? ` (${detail})` : ''}, so I am staying in ` +
              'offline-knowledge mode — answering from the verified project facts. Model loading works' +
              'best on Chrome, Safari, or Edge.',
          )
        }
      })
  }

  const boot = async () => {
    void buildSystemPrompt().then((s) => {
      digest.current = s
    })
    if (!(await webgpuAvailable())) {
      setStatus({ phase: 'offline' })
      pushSystem(offlineNote({ phase: 'offline' }))
      return
    }
    const target = targetFor(modeRef.current)
    setStatus({ phase: 'loading', primary: target, progress: {} })
    pushSystem(
      `One-time setup: I am downloading ${MODELS[target].label} (≈${Math.round(MODELS[target].approxMb / 100) / 10} GB; ` +
        `your browser caches it for next time). I can already answer from the project facts.`,
    )
    ensureLoading(target)
    // Hard 20 s watchdog: backstop for the projected-time gate.
    window.setTimeout(() => {
      if (serving.current == null && modeRef.current === 'auto' && openRef.current) {
        if (!loading.current.has('qwen-1.5b')) {
          if (!gateFired.current) {
            gateFired.current = true
            pushSystem('The download is taking a while — switching replies to the 1.5B model while the 3B finishes.')
          }
          ensureLoading('qwen-1.5b')
        }
      }
    }, LOAD_BUDGET_SECONDS * 1000)
  }

  useEffect(() => {
    if (!open || bootStarted.current) return
    bootStarted.current = true
    void boot()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open])

  const onModeChange = (m: EngineMode) => {
    setMode(m)
    modeRef.current = m
    try {
      localStorage.setItem(ENGINE_MODE_KEY, m)
    } catch {
      /* preference simply won't persist */
    }
    const target = targetFor(m)
    if (serving.current === target) return
    if (statusRef.current.phase === 'offline') return
    // The selected engine already loaded (e.g. finished in the background)
    // → serve it right away; otherwise keep what is serving and start it.
    if (engines.current[target]) {
      serving.current = target
      setStatus({ phase: 'ready', serving: target, loading: [...loading.current] })
      return
    }
    setStatus((s) => (s.phase === 'loading' ? { ...s, primary: target } : s))
    ensureLoading(target)
  }

  /* ---------------- answering ---------------- */

  const answerOffline = (question: string) => {
    const a = offlineAnswer(question, offlineNote(statusRef.current))
    push({ role: 'assistant', content: a, note: 'offline knowledge base' })
    if (speakOnRef.current) speak(a)
  }

  const send = (raw?: string) => {
    const text = (raw ?? input).trim()
    if (!text || abort.current) return
    setInput('')
    push({ role: 'user', content: text })
    history.current.push({ role: 'user', content: text })

    const st = statusRef.current
    const engine = serving.current ? engines.current[serving.current] : null
    if (engine && serving.current) {
      // `text` is already in `history` (pushed above) and goes into the turn.
      void generate(engine, serving.current)
    } else if (st.phase === 'offline' || st.phase === 'loading' || st.phase === 'error') {
      answerOffline(text)
    }
    // 'idle' cannot happen (boot runs on first open)
  }

  const generate = async (engine: MLCEngine, key: ModelKey) => {
    const aid = idSeq.current++
    setMessages((ms) => [
      ...ms,
      { id: aid, role: 'assistant', content: '', pending: true, note: `${MODELS[key].short} · in your browser` },
    ])
    const ctrl = new AbortController()
    abort.current = ctrl
    let full = ''
    try {
      const sys = digest.current ?? 'You are Islet, a concise assistant for a health-data machine-learning project app.'
      const msgs: ChatMessage[] = [
        { role: 'system', content: sys },
        ...history.current.slice(-8),
      ]
      full = await engineChat(engine, msgs, (d) => {
        full += d
        patch(aid, { content: full })
      }, ctrl.signal)
    } catch {
      full =
        full ||
        'That answer failed to generate — you can try rephrasing, or ask about the data, the models, or the results.'
    } finally {
      abort.current = null
      history.current.push({ role: 'assistant', content: full })
      if (history.current.length > 10) history.current = history.current.slice(-10)
      patch(aid, { content: full, pending: false })
      if (speakOnRef.current) speak(full)
    }
  }

  /* ---------------- voice ---------------- */

  const onMic = () => {
    if (listening) return
    if (!startRecognition(
      (t) => setInput(t),
      (t) => send(t),
      () => setListening(false),
    )) {
      /* unsupported — button is hidden anyway */
    }
    setListening(true)
  }

  /* ---------------- panel lifecycle ---------------- */

  const toggle = () => {
    const next = !openRef.current
    setOpen(next)
    if (next) {
      window.setTimeout(() => inputRef.current?.focus(), 120)
    } else {
      abort.current?.abort()
      abort.current = null
      setListening(false)
      stopSpeaking()
    }
  }

  useEffect(() => {
    if (!open) return
    const onKey = (e: globalThis.KeyboardEvent) => {
      if (e.key === 'Escape') toggle()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open])

  useEffect(() => {
    const el = listRef.current
    if (el) el.scrollTop = el.scrollHeight
  }, [messages])

  /* ---------------- render ---------------- */

  const canMic = recognitionSupported()
  const canSpeak = ttsSupported()

  return (
    <>
      <button
        id="chat-fab"
        type="button"
        className={`chat-fab${open ? ' chat-fab--open' : ''}`}
        onClick={toggle}
        aria-label={open ? 'Close Islet' : 'Open Islet'}
        aria-expanded={open}
      >
        <svg viewBox="0 0 24 24" aria-hidden="true">
          {open ? (
            <path d="M6 6l12 12M18 6L6 18" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
          ) : (
            <path
              d="M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9L12 3zM19 15l.9 2.1L22 18l-2.1.9L19 21l-.9-2.1L16 18l2.1-.9L19 15z"
              fill="currentColor"
            />
          )}
        </svg>
      </button>

      <div
        className={`chat${open ? ' chat--open' : ''}`}
        role="dialog"
        aria-label="Islet — project assistant"
        aria-hidden={!open}
      >
        <div className="chat__head">
          <div className="chat__idblock">
            <h3 className="chat__title">Ask Islet</h3>
            {statusLabel(status, mode) ? (
              <span className={`chat__status chat__status--${status.phase}`} aria-live="polite">
                {statusLabel(status, mode)}
              </span>
            ) : null}
          </div>
          <div className="chat__controls">
            {status.phase !== 'offline' && status.phase !== 'idle' ? (
              <div className="chat__modes" role="group" aria-label="Model size">
                {MODE_OPTIONS.map((o) => (
                  <button
                    key={o.value}
                    type="button"
                    className={`chip${mode === o.value ? ' chip--on' : ''}`}
                    aria-pressed={mode === o.value}
                    onClick={() => onModeChange(o.value)}
                  >
                    {o.label}
                  </button>
                ))}
              </div>
            ) : null}
            {canSpeak ? (
              <button
                type="button"
                className={`icon-btn${speakOn ? ' icon-btn--on' : ''}`}
                aria-pressed={speakOn}
                aria-label={speakOn ? 'Stop speaking replies' : 'Speak replies aloud'}
                title={speakOn ? 'Stop speaking replies' : 'Speak replies aloud'}
                onClick={() => {
                  if (speakOn) stopSpeaking()
                  setSpeakOn(!speakOn)
                }}
              >
                {speakOn ? '🔊' : '🔇'}
              </button>
            ) : null}
            <button type="button" className="icon-btn" aria-label="Close Islet" onClick={toggle}>
              ✕
            </button>
          </div>
        </div>

        {status.phase === 'loading' ? (
          <div className="chat__progress" aria-live="polite">
            {(Object.keys(progress) as ModelKey[]).map((k) => {
              const p = progress[k]
              if (!p) return null
              return (
                <div key={k} className="chat__load">
                  <div className="chat__loadrow">
                    <span className="chat__loadname">{MODELS[k].label}</span>
                    <span className="chat__loadmeta">
                      {p.pct}% · {Math.round(p.mb).toLocaleString('en-US')} MB
                      {p.etaSec > 0 ? ` · ~${p.etaSec}s left` : ''}
                    </span>
                  </div>
                  <div className="chat__loadbar">
                    <span style={{ width: `${p.pct}%` }} />
                  </div>
                </div>
              )
            })}
          </div>
        ) : null}

        <div className="chat__msgs" ref={listRef}>
          {messages.map((m) => (
            <div key={m.id} className={`chat__msg chat__msg--${m.role}`}>
              <p>{m.content || (m.pending ? '…' : '')}</p>
              {m.note ? <span className="chat__note">{m.note}</span> : null}
            </div>
          ))}
        </div>

        <div className="chat__inputrow">
          {canMic ? (
            <button
              type="button"
              className={`icon-btn chat__mic${listening ? ' chat__mic--live' : ''}`}
              aria-label={listening ? 'Listening…' : 'Dictate your question'}
              aria-pressed={listening}
              onClick={onMic}
            >
              <svg viewBox="0 0 24 24" aria-hidden="true">
                <path
                  d="M12 3a3 3 0 0 1 3 3v5a3 3 0 1 1-6 0V6a3 3 0 0 1 3-3zM5 11a1 1 0 1 1 2 0 5 5 0 0 0 10 0 1 1 0 1 1 2 0 7 7 0 0 1-6 6.9V21h2a1 1 0 1 1 0 2h-6a1 1 0 1 1 0-2h2v-3.1A7 7 0 0 1 5 11z"
                  fill="currentColor"
                />
              </svg>
            </button>
          ) : null}
          <input
            ref={inputRef}
            className="chat__input"
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') send()
            }}
            placeholder={listening ? 'Listening…' : 'Ask about the data, models, or results'}
            aria-label="Ask a question"
            disabled={listening}
          />
          <button type="button" className="btn btn--primary btn--sm" onClick={() => send()} disabled={!input.trim()}>
            Send
          </button>
        </div>

        <p className="chat__disclaimer">
          Runs entirely in your browser · best on Chrome, Safari, or Edge · answers may be wrong —
          the notebook is the source of truth
        </p>
      </div>
    </>
  )
}
