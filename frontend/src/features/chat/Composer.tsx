import { useCallback, useRef, useState, type FormEvent, type KeyboardEvent } from 'react'
import {
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  Cloud,
  Loader2,
  Mic,
  Paperclip,
  Plus,
  Send,
  Square,
  X,
} from 'lucide-react'
import { ApiError, api } from '@/api/client'
import {
  formatVoiceTimer,
  useVoiceRecorder,
  type RecordedAudioPayload,
} from '@/hooks/useVoiceRecorder'
import { useChatStore } from '@/store/useChatStore'
import { useToastStore } from '@/store/useToastStore'
import { useWorkspaceStore } from '@/store/useWorkspaceStore'
import type { VoiceTranscribeResponse } from '@/types'

interface ComposerProps {
  inputValue: string
  setInputValue: (val: string) => void
}

interface VoiceChipState {
  pastedText: string
  detectedLanguage: string
  needsReview: boolean
  startOffset: number
  endOffset: number
}

const LANGUAGE_LABELS: Record<string, string> = {
  hi: 'Hindi',
  or: 'Odia',
  en: 'English',
  bn: 'Bengali',
}

export function formatDetectedLanguage(code: string): string {
  const normalized = (code || '').trim().toLowerCase()
  return LANGUAGE_LABELS[normalized] || (normalized ? normalized.toUpperCase() : 'Unknown')
}

export function appendVoiceTranscript(
  existing: string,
  transcript: string,
): { nextText: string; startOffset: number; endOffset: number } {
  const clean = transcript.trim()
  if (!clean) {
    return { nextText: existing, startOffset: existing.length, endOffset: existing.length }
  }
  if (!existing) {
    return { nextText: clean, startOffset: 0, endOffset: clean.length }
  }
  const needsSpace = !/\s$/.test(existing)
  const prefix = needsSpace ? `${existing} ` : existing
  const nextText = `${prefix}${clean}`
  return {
    nextText,
    startOffset: prefix.length,
    endOffset: nextText.length,
  }
}

export function removeVoiceSegment(
  current: string,
  pastedText: string,
  startOffset: number,
  endOffset: number,
): string {
  if (!pastedText) return current
  if (current.slice(startOffset, endOffset) === pastedText) {
    const before = current.slice(0, startOffset)
    const after = current.slice(endOffset)
    if (before.endsWith(' ') && !after) {
      return before.slice(0, -1)
    }
    if (before.endsWith(' ') && after.startsWith(' ')) {
      return before + after.slice(1)
    }
    return (before + after).trimEnd()
  }
  const idx = current.lastIndexOf(pastedText)
  if (idx === -1) return current
  const before = current.slice(0, idx)
  const after = current.slice(idx + pastedText.length)
  if (before.endsWith(' ') && !after) {
    return before.slice(0, -1)
  }
  return (before + after).trimEnd()
}

export function Composer({ inputValue, setInputValue }: ComposerProps) {
  const fileInputRef = useRef<HTMLInputElement>(null)
  const formRef = useRef<HTMLFormElement>(null)
  const textareaRef = useRef<HTMLTextAreaElement>(null)
  const latestInputRef = useRef<string>(inputValue)
  latestInputRef.current = inputValue
  const lastRecordingRef = useRef<RecordedAudioPayload | null>(null)

  const [voiceChip, setVoiceChip] = useState<VoiceChipState | null>(null)
  const [liveAnnouncement, setLiveAnnouncement] = useState('')

  const isStreaming = useChatStore((s) => s.isStreaming)
  const pendingAttachments = useChatStore((s) => s.pendingAttachments)
  const attachFiles = useChatStore((s) => s.attachFiles)
  const removePendingAttachment = useChatStore((s) => s.removePendingAttachment)
  const sendMessage = useChatStore((s) => s.sendMessage)
  const stopStreaming = useChatStore((s) => s.stopStreaming)

  const addToast = useToastStore((s) => s.addToast)

  const activeChatId = useWorkspaceStore((s) => s.activeChatId)
  const draftThinkMode = useWorkspaceStore((s) => s.draftThinkMode)
  const thinkModeByChat = useWorkspaceStore((s) => s.thinkModeByChat)
  const setActiveThinkMode = useWorkspaceStore((s) => s.setActiveThinkMode)
  const thinkMode = activeChatId ? (thinkModeByChat[activeChatId] ?? false) : draftThinkMode

  const applyVoiceResult = useCallback(
    (res: VoiceTranscribeResponse) => {
      const { nextText, startOffset, endOffset } = appendVoiceTranscript(
        latestInputRef.current,
        res.text,
      )
      setInputValue(nextText)
      setVoiceChip({
        pastedText: res.text.trim(),
        detectedLanguage: res.detected_language,
        needsReview: res.needs_review,
        startOffset,
        endOffset,
      })
      setLiveAnnouncement('Voice text pasted into message box. Review and press Send when ready.')

      // Focus input and place caret at end without auto-sending
      window.setTimeout(() => {
        const el = textareaRef.current
        if (el) {
          el.focus()
          el.setSelectionRange(nextText.length, nextText.length)
        }
      }, 0)
    },
    [setInputValue],
  )

  const submitVoicePayload = useCallback(
    async (
      payload: RecordedAudioPayload,
      setStateFn: (st: 'idle' | 'recording' | 'processing' | 'error') => void,
    ) => {
      lastRecordingRef.current = payload
      setStateFn('processing')
      setLiveAnnouncement('Transcribing voice...')
      try {
        const res = await api.transcribeVoice(
          payload.blob,
          payload.filename,
          'auto',
          payload.durationSec,
          payload.peakLevel,
        )
        applyVoiceResult(res)
        setStateFn('idle')
      } catch (err) {
        const msg =
          err instanceof Error
            ? err.message
            : 'Could not transcribe voice audio right now. Please try again.'
        const isClientAudioRejection = err instanceof ApiError && err.status === 400
        setStateFn('error')
        setLiveAnnouncement(msg)
        addToast(msg, 'error', {
          label: 'Retry',
          onClick: () => {
            if (isClientAudioRejection) {
              void startRecordingRef.current()
            } else if (lastRecordingRef.current) {
              void submitVoicePayload(lastRecordingRef.current, setStateFn)
            }
          },
        })
      }
    },
    [addToast, applyVoiceResult],
  )

  const recorderStateSetterRef = useRef<(st: 'idle' | 'recording' | 'processing' | 'error') => void>(
    () => {},
  )

  const handleVoiceError = useCallback(
    (msg: string) => {
      setLiveAnnouncement(msg)
      addToast(msg, 'error', {
        label: 'Retry',
        onClick: () => {
          void startRecordingRef.current()
        },
      })
    },
    [addToast],
  )

  const handleRecorded = useCallback(
    (payload: RecordedAudioPayload) => {
      void submitVoicePayload(payload, recorderStateSetterRef.current)
    },
    [submitVoicePayload],
  )

  const {
    recorderState,
    setRecorderState,
    elapsedSec,
    audioLevel,
    startRecording,
    stopRecording,
  } = useVoiceRecorder({
    maxSeconds: 60,
    onRecorded: handleRecorded,
    onError: handleVoiceError,
  })

  recorderStateSetterRef.current = setRecorderState
  const startRecordingRef = useRef(startRecording)
  startRecordingRef.current = startRecording

  const isProcessingVoice = recorderState === 'processing'
  const isRecordingVoice = recorderState === 'recording'
  const micDisabled = isStreaming || isProcessingVoice

  const handleMicClick = () => {
    if (micDisabled) return
    if (isRecordingVoice) {
      setLiveAnnouncement('Stopping recording...')
      stopRecording()
    } else {
      setLiveAnnouncement('Recording voice input. Speak in Hindi, Odia, or English.')
      void startRecording()
    }
  }

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault()
    if (isStreaming) {
      await stopStreaming()
      return
    }
    const text = inputValue.trim()
    if (!text) return
    setVoiceChip(null)
    setInputValue('')
    await sendMessage(text)
  }

  // IME-safe Enter-to-submit (ignores composition events & Safari keyCode 229)
  const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      if (e.nativeEvent.isComposing || e.keyCode === 229) {
        return
      }
      if (!isStreaming && !isProcessingVoice && inputValue.trim()) {
        formRef.current?.requestSubmit()
      }
    }
  }

  const handleUndoVoice = () => {
    if (!voiceChip) return
    const next = removeVoiceSegment(
      inputValue,
      voiceChip.pastedText,
      voiceChip.startOffset,
      voiceChip.endOffset,
    )
    setInputValue(next)
    setVoiceChip(null)
    setLiveAnnouncement('Voice text removed.')
    textareaRef.current?.focus()
  }

  const micAriaLabel = isRecordingVoice
    ? 'Stop recording'
    : isProcessingVoice
      ? 'Transcribing voice...'
      : 'Start voice input'

  const langLabel = voiceChip ? formatDetectedLanguage(voiceChip.detectedLanguage) : ''

  return (
    <div className="px-3 pb-4 pt-2 sm:px-6">
      <div className="mx-auto max-w-4xl">
        <span className="visually-hidden" role="status" aria-live="polite">
          {liveAnnouncement}
        </span>

        {/* Removable attachment chips with upload/ingestion progress */}
        {pendingAttachments.length > 0 && (
          <div className="mb-2.5 flex flex-wrap gap-2" aria-label="Attached files">
            {pendingAttachments.map((att) => {
              const isBusy =
                att.status === 'uploading' ||
                att.status === 'queued' ||
                att.status === 'processing'
              const pct = Math.max(0, Math.min(100, att.progress ?? 0))
              const stageLabel =
                att.status === 'uploading' ? 'uploading' : att.stage || att.status

              return (
                <div
                  key={att.localId}
                  className="relative overflow-hidden flex items-center gap-2 rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 px-3 py-1.5 text-xs"
                >
                  <Paperclip className="h-3.5 w-3.5 text-slate-500 shrink-0" aria-hidden="true" />
                  <span className="max-w-[160px] truncate font-medium">{att.fileName}</span>

                  {att.status === 'uploading' && (
                    <span className="text-blue-600 dark:text-blue-400 font-mono">
                      uploading {pct}%
                    </span>
                  )}
                  {(att.status === 'queued' || att.status === 'processing') && (
                    <span className="inline-flex items-center gap-1 text-amber-600 dark:text-amber-400 font-mono">
                      <Loader2 className="h-3 w-3 animate-spin" aria-hidden="true" />
                      <span>
                        {stageLabel} {pct}%
                      </span>
                    </span>
                  )}
                  {att.status === 'ready' && (
                    <CheckCircle2
                      className="h-3.5 w-3.5 text-emerald-600 dark:text-emerald-400"
                      aria-label="Ready"
                    />
                  )}
                  {att.status === 'failed' && (
                    <AlertCircle
                      className="h-3.5 w-3.5 text-red-600 dark:text-red-400"
                      aria-label={att.error || 'Failed'}
                    />
                  )}

                  <button
                    type="button"
                    onClick={() => removePendingAttachment(att.localId)}
                    aria-label={`Remove ${att.fileName}`}
                    className="rounded p-0.5 text-slate-400 hover:text-slate-700 dark:hover:text-slate-200"
                  >
                    <X className="h-3.5 w-3.5" aria-hidden="true" />
                  </button>

                  {isBusy && (
                    <div
                      aria-hidden="true"
                      className="absolute bottom-0 left-0 right-0 h-0.5 bg-slate-200 dark:bg-slate-700"
                    >
                      <div
                        className={`h-full transition-all duration-300 ${
                          att.status === 'uploading' ? 'bg-blue-500' : 'bg-amber-500'
                        }`}
                        style={{ width: `${pct}%` }}
                      />
                    </div>
                  )}
                </div>
              )
            })}
          </div>
        )}

        {/* Wireframe composer: [ + Attach ] [ "Ask anything" ] [ Language + Mic ] [ Think chip ] [ Send / Stop ] */}
        <form
          ref={formRef}
          onSubmit={handleSubmit}
          className="flex flex-wrap sm:flex-nowrap items-end gap-1.5 sm:gap-2 rounded-2xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 p-2 shadow-sm focus-within:border-blue-500"
        >
          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept=".png,.jpg,.jpeg,.pdf,.docx,.xlsx"
            className="hidden"
            onChange={(e) => {
              const list = e.target.files ? Array.from(e.target.files) : []
              if (list.length > 0) void attachFiles(list)
              e.target.value = ''
            }}
          />

          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            aria-label="Attach files (PNG, JPG, PDF, DOCX, XLSX)"
            className="h-10 w-10 shrink-0 inline-flex items-center justify-center rounded-xl text-slate-600 dark:text-slate-300 hover:bg-slate-200 dark:hover:bg-slate-800 transition-colors"
          >
            <Plus className="h-5 w-5" aria-hidden="true" />
          </button>

          <label htmlFor="chat-message-input" className="visually-hidden">
            Ask anything
          </label>
          <textarea
            ref={textareaRef}
            id="chat-message-input"
            rows={1}
            value={inputValue}
            onChange={(e) => setInputValue(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Ask anything"
            className="composer-textarea min-w-[120px] flex-1 resize-none bg-transparent px-2 py-2 text-sm text-slate-900 dark:text-slate-100 placeholder:text-slate-400 focus:outline-none"
          />

          {/* Mic button just before Think chip */}
          <button
            type="button"
            onClick={handleMicClick}
            disabled={micDisabled}
            aria-label={micAriaLabel}
            aria-pressed={isRecordingVoice}
            title={
              isRecordingVoice
                ? 'Click to stop recording'
                : 'Speak in Hindi, Odia or English'
            }
            className={`h-9 shrink-0 inline-flex items-center gap-1.5 rounded-full border px-2.5 text-xs font-medium transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 disabled:opacity-50 disabled:cursor-not-allowed ${
              isRecordingVoice
                ? 'border-red-500 bg-red-50 text-red-700 dark:border-red-500 dark:bg-red-950/60 dark:text-red-300 animate-pulse'
                : isProcessingVoice
                  ? 'border-blue-300 bg-blue-50 text-blue-700 dark:border-blue-700 dark:bg-blue-950/60 dark:text-blue-200'
                  : 'border-slate-300 bg-white text-slate-600 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300 dark:hover:bg-slate-800'
            }`}
          >
            {isProcessingVoice ? (
              <>
                <Loader2 className="h-3.5 w-3.5 animate-spin shrink-0" aria-hidden="true" />
                <span className="hidden sm:inline">Transcribing voice...</span>
                <span className="sm:hidden">Processing...</span>
              </>
            ) : isRecordingVoice ? (
              <>
                <Mic className="h-3.5 w-3.5 text-red-600 dark:text-red-400 shrink-0" aria-hidden="true" />
                <span className="font-mono tabular-nums">{formatVoiceTimer(elapsedSec)}</span>
                <span className="inline-flex items-end gap-0.5 h-3.5" aria-hidden="true">
                  {[0.4, 0.8, 1.0, 0.6].map((scale, idx) => (
                    <span
                      key={idx}
                      className="w-0.5 rounded-full bg-red-500 transition-all duration-100"
                      style={{
                        height: `${Math.max(25, Math.round((0.25 + audioLevel * 0.75) * scale * 100))}%`,
                      }}
                    />
                  ))}
                </span>
              </>
            ) : (
              <Mic className="h-4 w-4" aria-hidden="true" />
            )}
          </button>

          <button
            type="button"
            aria-pressed={thinkMode}
            disabled={isStreaming}
            title="Deep research: plans, searches the knowledge base and the web, then writes a full report."
            onClick={() => void setActiveThinkMode(!thinkMode)}
            className={`h-9 px-3 shrink-0 inline-flex items-center gap-1.5 rounded-full border text-xs font-medium transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 disabled:opacity-50 disabled:cursor-not-allowed ${
              thinkMode
                ? 'border-blue-500 bg-blue-50 text-blue-700 dark:border-blue-400 dark:bg-blue-950/60 dark:text-blue-200'
                : 'border-slate-300 bg-white text-slate-600 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300 dark:hover:bg-slate-800'
            }`}
          >
            <Cloud className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Think</span>
          </button>

          {isStreaming ? (
            <button
              type="submit"
              aria-label="Stop generating"
              className="h-10 px-3.5 shrink-0 inline-flex items-center gap-1.5 rounded-xl bg-red-600 text-white text-xs font-semibold hover:bg-red-700 transition-colors"
            >
              <Square className="h-3.5 w-3.5 fill-current" aria-hidden="true" />
              <span>Stop</span>
            </button>
          ) : (
            <button
              type="submit"
              disabled={!inputValue.trim() || isProcessingVoice}
              aria-label="Send message"
              className="h-10 w-10 shrink-0 inline-flex items-center justify-center rounded-xl bg-slate-900 text-white dark:bg-slate-100 dark:text-slate-900 hover:opacity-90 disabled:opacity-40 transition-opacity"
            >
              <Send className="h-4 w-4" aria-hidden="true" />
            </button>
          )}
        </form>

        {/* Dismissible direct voice input / review chip under the input */}
        {voiceChip && (
          <div
            role="status"
            className={`mt-2 rounded-xl border px-3 py-2 text-xs transition-colors ${
              voiceChip.needsReview
                ? 'border-amber-300 bg-amber-50 text-amber-900 dark:border-amber-800 dark:bg-amber-950/50 dark:text-amber-200'
                : 'border-slate-200 bg-slate-50 text-slate-700 dark:border-slate-700 dark:bg-slate-800/80 dark:text-slate-200'
            }`}
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-1.5">
                {voiceChip.needsReview && (
                  <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-amber-600 dark:text-amber-400" aria-hidden="true" />
                )}
                <span>{`Voice input (${langLabel})`}</span>
                {voiceChip.needsReview && (
                  <span className="font-medium">
                    · Please check before sending.
                  </span>
                )}
                <span aria-hidden="true">·</span>
                <button
                  type="button"
                  onClick={handleUndoVoice}
                  className="font-semibold underline underline-offset-2 hover:opacity-80"
                >
                  Undo
                </button>
              </div>

              <button
                type="button"
                onClick={() => setVoiceChip(null)}
                aria-label="Dismiss voice input notice"
                className="rounded p-0.5 opacity-70 hover:opacity-100"
              >
                <X className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
