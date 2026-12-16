import type {
  AppSettings,
  Chat,
  DomainType,
  ExecutionMode,
  FileStatusResponse,
  IngestedFile,
  InterruptPayload,
  MemoryRecord,
  MemoryType,
  Message,
  Project,
  ResearchSource,
  ResearchTodo,
  ResponseBlock,
  ResumeDecision,
  VoiceLanguageHint,
  VoiceTranscribeResponse,
} from '@/types'

const API_BASE = import.meta.env.VITE_API_BASE_URL || '/api'

export class ApiError extends Error {
  status: number

  constructor(message: string, status: number) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      ...(init?.body instanceof FormData ? {} : { 'Content-Type': 'application/json' }),
      ...init?.headers,
    },
  })

  if (!res.ok) {
    let message = `Request failed (${res.status})`
    try {
      const payload = (await res.json()) as { error?: { message?: string }; detail?: string }
      message = payload.error?.message || payload.detail || message
    } catch {
      // ignore non-JSON error body
    }
    throw new ApiError(message, res.status)
  }

  if (res.status === 204) {
    return undefined as T
  }
  return res.json() as Promise<T>
}

export const api = {
  // Settings
  getSettings: () => request<AppSettings>('/settings'),
  updateSettings: (data: Partial<Pick<AppSettings, 'bot_name' | 'theme' | 'confirm_memory_writes'>>) =>
    request<AppSettings>('/settings', { method: 'PATCH', body: JSON.stringify(data) }),

  // Projects
  listProjects: () => request<Project[]>('/projects'),
  createProject: (data: { name: string; domain?: DomainType; description?: string }) =>
    request<Project>('/projects', { method: 'POST', body: JSON.stringify(data) }),
  updateProject: (id: string, data: Partial<{ name: string; domain: DomainType; description: string }>) =>
    request<Project>(`/projects/${id}`, { method: 'PATCH', body: JSON.stringify(data) }),
  deleteProject: (id: string) => request<void>(`/projects/${id}`, { method: 'DELETE' }),

  // Chats & Messages
  listChats: (projectId: string) => request<Chat[]>(`/projects/${projectId}/chats`),
  createChat: (projectId: string, title = 'New Chat', thinkMode = false) =>
    request<Chat>(`/projects/${projectId}/chats`, {
      method: 'POST',
      body: JSON.stringify({ title, think_mode: thinkMode }),
    }),
  updateChat: (chatId: string, data: { title?: string; think_mode?: boolean }) =>
    request<Chat>(`/chats/${chatId}`, { method: 'PATCH', body: JSON.stringify(data) }),
  deleteChat: (chatId: string) => request<void>(`/chats/${chatId}`, { method: 'DELETE' }),
  listMessages: (chatId: string) => request<Message[]>(`/chats/${chatId}/messages`),

  // Files
  listProjectFiles: (projectId: string) => request<IngestedFile[]>(`/projects/${projectId}/files`),
  getFileStatus: (fileId: string) => request<FileStatusResponse>(`/files/${fileId}/status`),
  retryFile: (fileId: string) =>
    request<FileStatusResponse>(`/files/${fileId}/retry`, { method: 'POST' }),
  deleteFile: (fileId: string) => request<void>(`/files/${fileId}`, { method: 'DELETE' }),

  uploadFileWithProgress: (
    projectId: string,
    file: File,
    domain: DomainType,
    onProgress: (pct: number) => void,
  ): Promise<IngestedFile> =>
    new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest()
      xhr.open('POST', `${API_BASE}/projects/${projectId}/files`)
      xhr.upload.onprogress = (ev) => {
        if (ev.lengthComputable) {
          onProgress(Math.round((ev.loaded / ev.total) * 100))
        }
      }
      xhr.onload = () => {
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(JSON.parse(xhr.responseText) as IngestedFile)
        } else {
          try {
            const err = JSON.parse(xhr.responseText) as { error?: { message?: string } }
            reject(new Error(err.error?.message || `Upload failed (${xhr.status})`))
          } catch {
            reject(new Error(`Upload failed (${xhr.status})`))
          }
        }
      }
      xhr.onerror = () => reject(new Error('Network error during file upload'))
      const form = new FormData()
      form.append('file', file)
      form.append('domain', domain)
      xhr.send(form)
    }),

  stopStream: (chatId: string) =>
    request<{ chat_id: string; stopped: boolean }>(`/chats/${chatId}/stop`, { method: 'POST' }),

  // Voice transcription (Groq Whisper + conditional Groq English translation)
  transcribeVoice: (
    audioBlob: Blob,
    filename: string,
    languageHint: VoiceLanguageHint = 'auto',
    durationSec?: number,
    peakLevel?: number,
  ) => {
    const form = new FormData()
    form.append('audio', audioBlob, filename)
    form.append('language_hint', languageHint)
    if (typeof durationSec === 'number' && Number.isFinite(durationSec)) {
      form.append('duration_sec', String(Number(durationSec.toFixed(2))))
    }
    if (typeof peakLevel === 'number' && Number.isFinite(peakLevel)) {
      form.append('peak_level', String(Number(peakLevel.toFixed(4))))
    }
    return request<VoiceTranscribeResponse>('/voice/transcribe', {
      method: 'POST',
      body: form,
    })
  },

  // Long-term memory
  listMemories: (projectId?: string, memoryType?: MemoryType, q?: string) => {
    const params = new URLSearchParams()
    if (projectId) params.set('project_id', projectId)
    if (memoryType) params.set('memory_type', memoryType)
    if (q) params.set('q', q)
    const qs = params.toString()
    return request<MemoryRecord[]>(`/memory${qs ? `?${qs}` : ''}`)
  },
  updateMemory: (
    memoryId: string,
    data: Partial<{ content: string; memory_type: MemoryType; confidence: number }>,
  ) => request<MemoryRecord>(`/memory/${memoryId}`, { method: 'PATCH', body: JSON.stringify(data) }),
  deleteMemory: (memoryId: string) => request<void>(`/memory/${memoryId}`, { method: 'DELETE' }),
  clearProjectMemories: (projectId: string) =>
    request<void>(`/memory?project_id=${encodeURIComponent(projectId)}`, { method: 'DELETE' }),
  forgetMatchingMemories: (projectId: string, query: string) =>
    request<{ deleted_count: number }>('/memory/forget', {
      method: 'POST',
      body: JSON.stringify({ project_id: projectId, query }),
    }),
}

export interface StreamHandlers {
  onAgentEvent?: (data: { step: string; message: string }) => void
  onToken?: (text: string) => void
  onBlock?: (block: ResponseBlock) => void
  onReportSection?: (block: ResponseBlock) => void
  onPlan?: (data: { run_id?: string; todos: ResearchTodo[] }) => void
  onPlanUpdate?: (data: { id: string; status: 'pending' | 'running' | 'done'; question?: string }) => void
  onSourceFound?: (source: ResearchSource) => void
  onInterrupt?: (interrupt: InterruptPayload) => void
  onTitleUpdated?: (data: { chat_id: string; title: string }) => void
  onDone?: (data: { message_id: string; status: string }) => void
  onError?: (message: string) => void
}

async function readSSEStream(
  url: string,
  body: unknown,
  handlers: StreamHandlers,
  signal: AbortSignal,
): Promise<void> {
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  })

  if (!res.ok || !res.body) {
    let msg = `Stream request failed (${res.status})`
    try {
      const err = (await res.json()) as { error?: { message?: string } }
      msg = err.error?.message || msg
    } catch {
      // ignore
    }
    throw new Error(msg)
  }

  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  const processFrame = (rawFrame: string) => {
    const lines = rawFrame.split(/\r?\n/)
    let eventName = 'message'
    const dataLines: string[] = []
    for (const line of lines) {
      if (line.startsWith('event:')) {
        eventName = line.slice(6).trim()
      } else if (line.startsWith('data:')) {
        dataLines.push(line.slice(5).trim())
      }
    }
    if (!dataLines.length) return
    const parsed = JSON.parse(dataLines.join('\n')) as Record<string, unknown>

    if (eventName === 'agent_event') {
      handlers.onAgentEvent?.(parsed as { step: string; message: string })
    } else if (eventName === 'token') {
      handlers.onToken?.(String(parsed.text ?? ''))
    } else if (eventName === 'block') {
      handlers.onBlock?.(parsed as unknown as ResponseBlock)
    } else if (eventName === 'report_section') {
      handlers.onReportSection?.(parsed as unknown as ResponseBlock)
    } else if (eventName === 'plan') {
      handlers.onPlan?.(parsed as { run_id?: string; todos: ResearchTodo[] })
    } else if (eventName === 'plan_update') {
      handlers.onPlanUpdate?.(
        parsed as { id: string; status: 'pending' | 'running' | 'done'; question?: string },
      )
    } else if (eventName === 'source_found') {
      handlers.onSourceFound?.(parsed as unknown as ResearchSource)
    } else if (eventName === 'interrupt') {
      handlers.onInterrupt?.(parsed as unknown as InterruptPayload)
    } else if (eventName === 'title_updated') {
      handlers.onTitleUpdated?.(parsed as { chat_id: string; title: string })
    } else if (eventName === 'done') {
      handlers.onDone?.(parsed as { message_id: string; status: string })
    } else if (eventName === 'error') {
      handlers.onError?.(String(parsed.message ?? 'Streaming error'))
    }
  }

  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    const parts = buffer.split(/\r?\n\r?\n/)
    buffer = parts.pop() ?? ''
    for (const part of parts) {
      if (part.trim()) processFrame(part)
    }
  }
  if (buffer.trim()) processFrame(buffer)
}

export async function streamChatSSE(
  chatId: string,
  payload: {
    message: string
    file_ids?: string[]
    attachment_ids?: string[]
    domain?: DomainType
    mode?: ExecutionMode
  },
  handlers: StreamHandlers,
  signal: AbortSignal,
): Promise<void> {
  return readSSEStream(`${API_BASE}/chats/${chatId}/stream`, payload, handlers, signal)
}

export async function resumeChatSSE(
  chatId: string,
  decision: ResumeDecision,
  handlers: StreamHandlers,
  signal: AbortSignal,
): Promise<void> {
  return readSSEStream(`${API_BASE}/chats/${chatId}/resume`, decision, handlers, signal)
}
