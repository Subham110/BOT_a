import { useEffect, useRef } from 'react'
import { Bot, Loader2, Paperclip, User } from 'lucide-react'
import { ResponseBlocks } from '@/features/blocks/ResponseBlocks'
import { ResearchProgressPanel } from '@/features/chat/ResearchProgressPanel'
import { ApprovalCard } from '@/features/hitl/ApprovalCard'
import { useChatStore } from '@/store/useChatStore'
import { useWorkspaceStore } from '@/store/useWorkspaceStore'
import type { AttachmentMeta, ResponseBlock } from '@/types'

function parseAttachments(raw?: string | null): AttachmentMeta[] {
  if (!raw) return []
  try {
    return JSON.parse(raw) as AttachmentMeta[]
  } catch {
    return []
  }
}

function parseBlocks(raw?: string | null): ResponseBlock[] {
  if (!raw) return []
  try {
    return JSON.parse(raw) as ResponseBlock[]
  } catch {
    return []
  }
}

export function MessageList({ onSelectPrompt }: { onSelectPrompt: (prompt: string) => void }) {
  const botName = useWorkspaceStore((s) => s.botName)
  const activeChatId = useWorkspaceStore((s) => s.activeChatId)

  const messagesByChat = useChatStore((s) => s.messagesByChat)
  const loadingMessages = useChatStore((s) => s.loadingMessages)
  const isStreaming = useChatStore((s) => s.isStreaming)
  const streamingChatId = useChatStore((s) => s.streamingChatId)
  const streamingMode = useChatStore((s) => s.streamingMode)
  const streamingText = useChatStore((s) => s.streamingText)
  const streamingBlocks = useChatStore((s) => s.streamingBlocks)
  const researchPlan = useChatStore((s) => s.researchPlan)
  const activityMessage = useChatStore((s) => s.activityMessage)
  const pendingInterruptByChat = useChatStore((s) => s.pendingInterruptByChat)
  const loadMessages = useChatStore((s) => s.loadMessages)
  const resumeInterrupt = useChatStore((s) => s.resumeInterrupt)

  const bottomRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (activeChatId) {
      void loadMessages(activeChatId)
    }
  }, [activeChatId, loadMessages])

  const messages = activeChatId ? (messagesByChat[activeChatId] ?? []) : []
  const showActiveStream = isStreaming && streamingChatId === activeChatId
  const pendingInterrupt = activeChatId ? pendingInterruptByChat[activeChatId] : null

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages.length, streamingText, activityMessage, pendingInterrupt])

  if (loadingMessages && messages.length === 0) {
    return (
      <div className="flex-1 overflow-y-auto p-6 space-y-4" aria-label="Loading chat history">
        <div className="ml-auto h-12 w-2/5 rounded-2xl bg-slate-200 dark:bg-slate-800 animate-pulse" />
        <div className="h-24 w-3/5 rounded-2xl bg-slate-200 dark:bg-slate-800 animate-pulse" />
        <div className="ml-auto h-10 w-1/3 rounded-2xl bg-slate-200 dark:bg-slate-800 animate-pulse" />
      </div>
    )
  }

  if (!activeChatId || (messages.length === 0 && !showActiveStream)) {
    return (
      <div className="flex-1 overflow-y-auto flex items-center justify-center p-6">
        <div className="max-w-lg w-full text-center space-y-4">
          <div className="inline-flex h-12 w-12 items-center justify-center rounded-2xl bg-amber-500 text-white shadow-sm">
            <Bot className="h-6 w-6" aria-hidden="true" />
          </div>
          <div>
            <h2 className="text-xl font-semibold tracking-tight">{botName} Workspace</h2>
            <p className="mt-1.5 text-sm text-slate-600 dark:text-slate-400">
              Ask anything or attach PNG, JPG, PDF, DOCX, and XLSX files below.
            </p>
          </div>
        </div>
      </div>
    )
  }

  return (
    <div className="flex-1 overflow-y-auto px-4 py-6 sm:px-6 space-y-5">
      <div className="mx-auto max-w-4xl space-y-5">
        {messages.map((msg) => {
          const isUser = msg.role === 'user'
          const attachments = parseAttachments(msg.attachments_json)
          const blocks = parseBlocks(msg.blocks_json)

          if (isUser) {
            return (
              <div key={msg.id} className="flex justify-end">
                <div className="max-w-[82%] sm:max-w-[70%] space-y-1.5">
                  {attachments.length > 0 && (
                    <div className="flex flex-wrap justify-end gap-1.5">
                      {attachments.map((att) => (
                        <span
                          key={att.id}
                          className="inline-flex items-center gap-1 rounded-lg bg-slate-200 dark:bg-slate-800 px-2.5 py-1 text-xs"
                        >
                          <Paperclip className="h-3 w-3" aria-hidden="true" />
                          {att.file_name}
                        </span>
                      ))}
                    </div>
                  )}
                  <div className="flex items-start justify-end gap-2.5">
                    <div className="rounded-2xl rounded-tr-sm bg-slate-900 text-white dark:bg-blue-600 px-4 py-2.5 text-sm leading-relaxed whitespace-pre-wrap shadow-sm">
                      {msg.content}
                    </div>
                    <div
                      className="h-7 w-7 shrink-0 rounded-full bg-slate-200 dark:bg-slate-800 flex items-center justify-center mt-0.5"
                      aria-hidden="true"
                    >
                      <User className="h-3.5 w-3.5" />
                    </div>
                  </div>
                </div>
              </div>
            )
          }

          return (
            <div key={msg.id} className="flex justify-start">
              <div className="flex items-start gap-3.5 max-w-[92%] sm:max-w-[85%]">
                <div
                  className="h-8 w-8 shrink-0 rounded-xl bg-amber-500 text-white shadow-sm flex items-center justify-center mt-0.5"
                  aria-hidden="true"
                >
                  <Bot className="h-[18px] w-[18px]" />
                </div>
                <div className="py-0.5 text-[15px] leading-[1.65] text-slate-800 dark:text-slate-200 flex-1 min-w-0">
                  {blocks.length > 0 ? (
                    <ResponseBlocks
                      blocks={blocks}
                      onSelectSuggestion={onSelectPrompt}
                    />
                  ) : (
                    <div className="whitespace-pre-wrap">{msg.content}</div>
                  )}
                  {msg.status === 'stopped' && (
                    <span className="mt-2 inline-block rounded bg-amber-100 dark:bg-amber-950/70 px-2 py-0.5 text-[11px] font-medium text-amber-800 dark:text-amber-300">
                      Stopped by user
                    </span>
                  )}
                </div>
              </div>
            </div>
          )
        })}

        {showActiveStream && (
          <div className="flex justify-start">
            <div className="flex items-start gap-3.5 max-w-[92%] sm:max-w-[85%]">
              <div
                className="h-8 w-8 shrink-0 rounded-xl bg-amber-500 text-white shadow-sm flex items-center justify-center mt-0.5"
                aria-hidden="true"
              >
                <Bot className="h-[18px] w-[18px]" />
              </div>
              <div className="py-0.5 text-[15px] leading-[1.65] text-slate-800 dark:text-slate-200 min-w-[14rem] flex-1">
                {researchPlan.length > 0 ? (
                  <ResearchProgressPanel
                    isStreaming={true}
                    mode={streamingMode}
                    todos={researchPlan}
                    activityMessage={activityMessage}
                  />
                ) : activityMessage ? (
                  <div className="mb-2 inline-flex items-center gap-1.5 rounded-full bg-blue-50 dark:bg-blue-950/60 px-2.5 py-0.5 text-xs text-blue-700 dark:text-blue-300">
                    <Loader2 className="h-3 w-3 animate-spin" aria-hidden="true" />
                    <span>{activityMessage}</span>
                  </div>
                ) : null}
                {streamingBlocks.length > 0 ? (
                  <ResponseBlocks
                    blocks={streamingBlocks}
                    onSelectSuggestion={onSelectPrompt}
                  />
                ) : streamingText ? (
                  <div className="whitespace-pre-wrap">{streamingText}</div>
                ) : (
                  <div className="h-4 w-32 rounded bg-slate-200 dark:bg-slate-800 animate-pulse" />
                )}
              </div>
            </div>
          </div>
        )}

        {pendingInterrupt && activeChatId && (
          <div className="flex justify-start">
            <div className="max-w-[92%] sm:max-w-[82%] w-full">
              <ApprovalCard
                interrupt={pendingInterrupt}
                disabled={isStreaming}
                onDecision={(decision) => void resumeInterrupt(activeChatId, decision)}
              />
            </div>
          </div>
        )}

        <div ref={bottomRef} />
      </div>
    </div>
  )
}
