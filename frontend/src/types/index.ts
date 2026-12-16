export type DomainType = 'general' | 'legal' | 'banking' | 'finance'

export interface Project {
  id: string
  user_id: string
  name: string
  domain: DomainType
  description: string
  created_at: string
  updated_at: string
}

export type ExecutionMode = 'fast' | 'research'

export interface Chat {
  id: string
  project_id: string
  user_id: string
  title: string
  think_mode?: boolean
  created_at: string
  updated_at: string
}

export interface AttachmentMeta {
  id: string
  file_name: string
  status: string
}

export interface CitationItem {
  source: string
  location: string
  url?: string
  snippet?: string
}

export type ResponseBlock =
  | { type: 'summary'; text: string }
  | { type: 'bullets'; title?: string; items: string[] }
  | { type: 'table'; title?: string; columns: string[]; rows: string[][] }
  | {
      type: 'comparison'
      title?: string
      options: Array<{
        name: string
        pros: string[]
        cons: string[]
        attributes?: Record<string, string>
      }>
      verdict?: string
    }
  | { type: 'steps'; title?: string; steps: string[] }
  | { type: 'citations'; items: CitationItem[] }
  | { type: 'suggestions'; items: string[] }
  | { type: 'confidence'; level: 'high' | 'medium' | 'low'; score?: number; rationale?: string }
  | { type: 'disclaimer'; domain?: string; text: string }

export interface Message {
  id: string
  chat_id: string
  project_id: string
  user_id: string
  role: 'user' | 'assistant' | 'system'
  content: string
  blocks_json?: string | null
  attachments_json?: string | null
  status: 'complete' | 'stopped' | 'interrupted' | 'error'
  mode?: ExecutionMode
  research_meta_json?: string | null
  created_at: string
}

export interface IngestedFile {
  id: string
  project_id: string
  user_id: string
  file_name: string
  content_type: string
  file_ext: string
  size_bytes: number
  domain: DomainType
  status: 'queued' | 'processing' | 'ready' | 'failed'
  progress?: number
  stage?: string
  chunk_count: number
  injection_flagged: boolean
  error_message?: string | null
  created_at: string
  updated_at: string
}

export interface FileStatusResponse {
  id: string
  file_name: string
  status: 'queued' | 'processing' | 'ready' | 'failed'
  progress: number
  stage: string
  chunk_count: number
  injection_flagged: boolean
  error_message?: string | null
  updated_at: string
}

export interface AppSettings {
  user_id: string
  bot_name: string
  theme: 'light' | 'dark'
  confirm_memory_writes: boolean
  updated_at: string
}

export interface PendingAttachment {
  localId: string
  fileId?: string
  fileName: string
  sizeBytes: number
  status: 'uploading' | 'queued' | 'processing' | 'ready' | 'failed'
  stage?: string
  error?: string
  progress: number
}

export interface ToastAction {
  label: string
  onClick: () => void
}

export interface ToastItem {
  id: string
  type: 'info' | 'success' | 'error'
  message: string
  action?: ToastAction
}

export type VoiceLanguageHint = 'auto' | 'hi' | 'or' | 'en'

export type VoiceRecorderState = 'idle' | 'recording' | 'processing' | 'error'

export interface VoiceTranscribeResponse {
  text: string
  detected_language: string
  needs_review: boolean
}

export type MemoryType = 'semantic' | 'episodic' | 'procedural'

export interface MemoryRecord {
  id: string
  user_id: string
  project_id: string
  memory_type: MemoryType
  content: string
  confidence: number
  source_chat_id: string
  created_at: string
  updated_at: string
  score?: number | null
}

export interface InterruptPayload {
  interrupt_id: string
  category:
    | 'sensitive_web_search'
    | 'low_confidence_or_conflict'
    | 'high_stakes_recommendation'
    | 'memory_write'
    | string
  reason: string
  reasoning: string
  proposed_action: string
  editable_content: string
  sources: string[]
}

export interface ResumeDecision {
  action: 'approve' | 'edit' | 'reject'
  edited_content?: string
  note?: string
}

export interface ResearchTodo {
  id: string
  specialist?: string
  question: string
  status: 'pending' | 'running' | 'done'
}

export interface ResearchSource {
  title: string
  location?: string
  url?: string | null
  source_type?: 'kb' | 'web' | string
  snippet?: string
}

export interface ResearchMeta {
  todos: ResearchTodo[]
  sources: ResearchSource[]
  source_count: number
  elapsed_sec: number
}
