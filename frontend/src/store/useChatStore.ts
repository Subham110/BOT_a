import { create } from 'zustand'
import { api, resumeChatSSE, streamChatSSE, type StreamHandlers } from '@/api/client'
import { useToastStore } from '@/store/useToastStore'
import { useWorkspaceStore } from '@/store/useWorkspaceStore'
import type {
  DomainType,
  ExecutionMode,
  InterruptPayload,
  Message,
  PendingAttachment,
  ResearchSource,
  ResearchTodo,
  ResponseBlock,
  ResumeDecision,
} from '@/types'

interface ChatState {
  messagesByChat: Record<string, Message[]>
  loadingMessages: boolean

  isStreaming: boolean
  streamingChatId: string | null
  streamingMode: ExecutionMode
  streamingText: string
  streamingBlocks: ResponseBlock[]
  researchPlan: ResearchTodo[]
  researchSources: ResearchSource[]
  activityMessage: string | null
  abortController: AbortController | null

  pendingInterruptByChat: Record<string, InterruptPayload | null>
  pendingAttachments: PendingAttachment[]

  loadMessages: (chatId: string) => Promise<void>
  attachFiles: (files: File[]) => Promise<void>
  removePendingAttachment: (localId: string) => void
  sendMessage: (text: string) => Promise<void>
  resumeInterrupt: (chatId: string, decision: ResumeDecision) => Promise<void>
  forgetMessageMemory: (projectId: string, text: string) => Promise<void>
  stopStreaming: () => Promise<void>
}

const ALLOWED_EXTS = ['.pdf', '.docx', '.xlsx', '.png', '.jpg', '.jpeg']

export const useChatStore = create<ChatState>((set, get) => ({
  messagesByChat: {},
  loadingMessages: false,

  isStreaming: false,
  streamingChatId: null,
  streamingMode: 'fast',
  streamingText: '',
  streamingBlocks: [],
  researchPlan: [],
  researchSources: [],
  activityMessage: null,
  abortController: null,

  pendingInterruptByChat: {},
  pendingAttachments: [],

  loadMessages: async (chatId) => {
    set({ loadingMessages: true })
    try {
      const msgs = await api.listMessages(chatId)
      set((s) => ({
        messagesByChat: { ...s.messagesByChat, [chatId]: msgs },
      }))
    } catch (err) {
      useToastStore
        .getState()
        .addToast(err instanceof Error ? err.message : 'Failed to load messages', 'error')
    } finally {
      set({ loadingMessages: false })
    }
  },

  attachFiles: async (files) => {
    const workspace = useWorkspaceStore.getState()
    let projectId = workspace.activeProjectId
    if (!projectId) {
      const proj = await workspace.createProject('Project 1', 'general')
      projectId = proj.id
    }
    const activeProject = useWorkspaceStore
      .getState()
      .projects.find((p) => p.id === projectId)
    const domain: DomainType = activeProject?.domain ?? 'general'

    for (const file of files) {
      const lower = file.name.toLowerCase()
      if (!ALLOWED_EXTS.some((ext) => lower.endsWith(ext))) {
        useToastStore
          .getState()
          .addToast(`Unsupported file "${file.name}". Allowed: PNG, JPG, PDF, DOCX, XLSX.`, 'error')
        continue
      }

      const localId = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`
      set((s) => ({
        pendingAttachments: [
          ...s.pendingAttachments,
          {
            localId,
            fileName: file.name,
            sizeBytes: file.size,
            status: 'uploading',
            progress: 0,
          },
        ],
      }))

      try {
        const uploaded = await api.uploadFileWithProgress(projectId, file, domain, (pct) => {
          set((s) => ({
            pendingAttachments: s.pendingAttachments.map((a) =>
              a.localId === localId ? { ...a, progress: pct } : a,
            ),
          }))
        })

        set((s) => ({
          pendingAttachments: s.pendingAttachments.map((a) =>
            a.localId === localId
              ? {
                  ...a,
                  fileId: uploaded.id,
                  status: uploaded.status,
                  stage: uploaded.stage ?? uploaded.status,
                  progress: uploaded.progress ?? 0,
                }
              : a,
          ),
        }))

        const poll = async () => {
          for (let attempt = 0; attempt < 360; attempt++) {
            const exists = get().pendingAttachments.some((a) => a.localId === localId)
            if (!exists) return
            try {
              const st = await api.getFileStatus(uploaded.id)
              set((s) => ({
                pendingAttachments: s.pendingAttachments.map((a) =>
                  a.localId === localId
                    ? {
                        ...a,
                        status: st.status,
                        stage: st.stage,
                        progress: st.progress,
                        error: st.error_message ?? undefined,
                      }
                    : a,
                ),
              }))
              if (st.status === 'ready' || st.status === 'failed') {
                await useWorkspaceStore.getState().refreshProjectFiles(projectId)
                if (st.status === 'failed') {
                  useToastStore
                    .getState()
                    .addToast(st.error_message || `Failed to ingest ${file.name}`, 'error')
                }
                return
              }
            } catch {
              // retry polling
            }
            await new Promise((r) => setTimeout(r, 1000))
          }

          const timeoutMsg = 'Processing timed out. Check KB Files in Settings to retry.'
          set((s) => ({
            pendingAttachments: s.pendingAttachments.map((a) =>
              a.localId === localId ? { ...a, status: 'failed', error: timeoutMsg } : a,
            ),
          }))
          useToastStore.getState().addToast(`${file.name}: ${timeoutMsg}`, 'error')
        }
        void poll()
      } catch (err) {
        const msg = err instanceof Error ? err.message : 'Upload failed'
        set((s) => ({
          pendingAttachments: s.pendingAttachments.map((a) =>
            a.localId === localId ? { ...a, status: 'failed', error: msg } : a,
          ),
        }))
        useToastStore.getState().addToast(msg, 'error')
      }
    }
  },

  removePendingAttachment: (localId) => {
    set((s) => ({
      pendingAttachments: s.pendingAttachments.filter((a) => a.localId !== localId),
    }))
  },

  sendMessage: async (text) => {
    const trimmed = text.trim()
    if (!trimmed || get().isStreaming) return

    const workspace = useWorkspaceStore.getState()
    let projectId = workspace.activeProjectId
    let chatId = workspace.activeChatId

    if (!projectId) {
      const proj = await workspace.createProject('Project 1', 'general')
      projectId = proj.id
    }
    if (!chatId) {
      const chat = await workspace.createChat(projectId)
      chatId = chat.id
    }

    const readyAttachments = get().pendingAttachments.filter(
      (a) => a.fileId && (a.status === 'ready' || a.status === 'queued' || a.status === 'processing'),
    )
    const attachmentIds = readyAttachments
      .map((a) => a.fileId)
      .filter((id): id is string => Boolean(id))

    const thinkEnabled = useWorkspaceStore.getState().getActiveThinkMode()
    const mode: ExecutionMode = thinkEnabled ? 'research' : 'fast'

    const optimisticUserMsg: Message = {
      id: `temp-${Date.now()}`,
      chat_id: chatId,
      project_id: projectId,
      user_id: 'default',
      role: 'user',
      content: trimmed,
      attachments_json: readyAttachments.length
        ? JSON.stringify(
            readyAttachments.map((a) => ({
              id: a.fileId,
              file_name: a.fileName,
              status: a.status,
            })),
          )
        : null,
      status: 'complete',
      mode,
      created_at: new Date().toISOString(),
    }

    const controller = new AbortController()
    set((s) => ({
      messagesByChat: {
        ...s.messagesByChat,
        [chatId]: [...(s.messagesByChat[chatId] ?? []), optimisticUserMsg],
      },
      pendingAttachments: [],
      pendingInterruptByChat: { ...s.pendingInterruptByChat, [chatId]: null },
      isStreaming: true,
      streamingChatId: chatId,
      streamingMode: mode,
      streamingText: '',
      streamingBlocks: [],
      researchPlan: [],
      researchSources: [],
      activityMessage: mode === 'research' ? 'Planning deep research...' : 'Searching knowledge base...',
      abortController: controller,
    }))

    const activeProject = useWorkspaceStore
      .getState()
      .projects.find((p) => p.id === projectId)

    const buildHandlers = (): StreamHandlers => ({
      onAgentEvent: (ev) => set({ activityMessage: ev.message }),
      onToken: (tok) => set((s) => ({ streamingText: s.streamingText + tok })),
      onBlock: (blk) => set((s) => ({ streamingBlocks: [...s.streamingBlocks, blk] })),
      onReportSection: (blk) => set((s) => ({ streamingBlocks: [...s.streamingBlocks, blk] })),
      onPlan: ({ todos }) => set({ researchPlan: todos }),
      onPlanUpdate: ({ id, status }) =>
        set((s) => ({
          researchPlan: s.researchPlan.map((t) => (t.id === id ? { ...t, status } : t)),
        })),
      onSourceFound: (src) =>
        set((s) => ({
          researchSources: [...s.researchSources, src],
        })),
      onInterrupt: (intr) =>
        set((s) => ({
          pendingInterruptByChat: { ...s.pendingInterruptByChat, [chatId]: intr },
        })),
      onTitleUpdated: ({ chat_id, title }) => {
        useWorkspaceStore.getState().updateChatTitleLocal(projectId, chat_id, title)
      },
      onError: (errMsg) => {
        useToastStore.getState().addToast(errMsg, 'error')
      },
    })

    try {
      await streamChatSSE(
        chatId,
        {
          message: trimmed,
          file_ids: attachmentIds,
          attachment_ids: attachmentIds,
          domain: activeProject?.domain ?? 'general',
          mode,
        },
        buildHandlers(),
        controller.signal,
      )
    } catch (err) {
      if ((err as Error).name !== 'AbortError') {
        useToastStore
          .getState()
          .addToast(err instanceof Error ? err.message : 'Streaming failed', 'error')
      }
    } finally {
      const hasInterrupt = Boolean(get().pendingInterruptByChat[chatId])
      set((s) => ({
        isStreaming: false,
        streamingChatId: null,
        streamingText: '',
        streamingBlocks: [],
        researchPlan: hasInterrupt ? s.researchPlan : [],
        researchSources: hasInterrupt ? s.researchSources : [],
        activityMessage: null,
        abortController: null,
      }))
      await get().loadMessages(chatId)
    }
  },

  resumeInterrupt: async (chatId, decision) => {
    if (get().isStreaming) return
    const workspace = useWorkspaceStore.getState()
    const projectId = workspace.activeProjectId
    const thinkEnabled = workspace.getActiveThinkMode()
    const controller = new AbortController()

    set((s) => ({
      pendingInterruptByChat: { ...s.pendingInterruptByChat, [chatId]: null },
      isStreaming: true,
      streamingChatId: chatId,
      streamingMode: thinkEnabled ? 'research' : s.streamingMode,
      streamingText: '',
      streamingBlocks: [],
      activityMessage: 'Resuming from checkpoint...',
      abortController: controller,
    }))

    try {
      await resumeChatSSE(
        chatId,
        decision,
        {
          onAgentEvent: (ev) => set({ activityMessage: ev.message }),
          onToken: (tok) => set((s) => ({ streamingText: s.streamingText + tok })),
          onBlock: (blk) => set((s) => ({ streamingBlocks: [...s.streamingBlocks, blk] })),
          onReportSection: (blk) => set((s) => ({ streamingBlocks: [...s.streamingBlocks, blk] })),
          onPlan: ({ todos }) => set({ researchPlan: todos }),
          onPlanUpdate: ({ id, status }) =>
            set((s) => ({
              researchPlan: s.researchPlan.map((t) => (t.id === id ? { ...t, status } : t)),
            })),
          onSourceFound: (src) =>
            set((s) => ({
              researchSources: [...s.researchSources, src],
            })),
          onInterrupt: (intr) =>
            set((s) => ({
              pendingInterruptByChat: { ...s.pendingInterruptByChat, [chatId]: intr },
            })),
          onTitleUpdated: ({ chat_id, title }) => {
            if (projectId) {
              useWorkspaceStore.getState().updateChatTitleLocal(projectId, chat_id, title)
            }
          },
          onError: (errMsg) => {
            useToastStore.getState().addToast(errMsg, 'error')
          },
        },
        controller.signal,
      )
    } catch (err) {
      if ((err as Error).name !== 'AbortError') {
        useToastStore
          .getState()
          .addToast(err instanceof Error ? err.message : 'Resume failed', 'error')
      }
    } finally {
      const hasInterrupt = Boolean(get().pendingInterruptByChat[chatId])
      set((s) => ({
        isStreaming: false,
        streamingChatId: null,
        streamingText: '',
        streamingBlocks: [],
        researchPlan: hasInterrupt ? s.researchPlan : [],
        researchSources: hasInterrupt ? s.researchSources : [],
        activityMessage: null,
        abortController: null,
      }))
      await get().loadMessages(chatId)
    }
  },

  forgetMessageMemory: async (projectId, text) => {
    try {
      const res = await api.forgetMatchingMemories(projectId, text)
      useToastStore
        .getState()
        .addToast(
          res.deleted_count > 0
            ? `Forgot ${res.deleted_count} related memory item(s)`
            : 'No matching saved memories found for this message',
          'info',
        )
    } catch (err) {
      useToastStore
        .getState()
        .addToast(err instanceof Error ? err.message : 'Failed to forget memory', 'error')
    }
  },

  stopStreaming: async () => {
    const { streamingChatId, abortController } = get()
    if (!streamingChatId) return
    abortController?.abort()
    try {
      await api.stopStream(streamingChatId)
    } catch {
      // ignore if stream already closed
    }
  },
}))
