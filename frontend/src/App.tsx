import { useEffect, useState, type DragEvent } from 'react'
import { Brain, FileStack, PanelLeft, UploadCloud } from 'lucide-react'
import { Sidebar } from '@/components/Sidebar'
import { ToastContainer } from '@/components/ToastContainer'
import { Composer } from '@/features/chat/Composer'
import { MessageList } from '@/features/chat/MessageList'
import { NewProjectDialog } from '@/features/projects/NewProjectDialog'
import { SettingsDialog } from '@/features/settings/SettingsDialog'
import { useChatStore } from '@/store/useChatStore'
import { useToastStore } from '@/store/useToastStore'
import { useWorkspaceStore } from '@/store/useWorkspaceStore'

export default function App() {
  const bootstrap = useWorkspaceStore((s) => s.bootstrap)
  const toggleSidebar = useWorkspaceStore((s) => s.toggleSidebar)
  const botName = useWorkspaceStore((s) => s.botName)
  const projects = useWorkspaceStore((s) => s.projects)
  const activeProjectId = useWorkspaceStore((s) => s.activeProjectId)
  const chatsByProject = useWorkspaceStore((s) => s.chatsByProject)
  const activeChatId = useWorkspaceStore((s) => s.activeChatId)
  const filesByProject = useWorkspaceStore((s) => s.filesByProject)
  const setActiveThinkMode = useWorkspaceStore((s) => s.setActiveThinkMode)

  const messagesByChat = useChatStore((s) => s.messagesByChat)
  const attachFiles = useChatStore((s) => s.attachFiles)
  const sendMessage = useChatStore((s) => s.sendMessage)
  const addToast = useToastStore((s) => s.addToast)

  const [newProjectOpen, setNewProjectOpen] = useState(false)
  const [settingsOpen, setSettingsOpen] = useState(false)
  const [settingsTab, setSettingsTab] = useState<'general' | 'files' | 'memory'>('general')
  const [inputValue, setInputValue] = useState('')
  const [isDragging, setIsDragging] = useState(false)

  useEffect(() => {
    void bootstrap().catch((err: unknown) => {
      addToast(err instanceof Error ? err.message : 'Failed to initialize workspace', 'error')
    })
  }, [bootstrap, addToast])

  const activeProject = projects.find((p) => p.id === activeProjectId)
  const activeChat = activeProjectId
    ? (chatsByProject[activeProjectId] ?? []).find((c) => c.id === activeChatId)
    : undefined
  const activeFileCount = activeProjectId ? (filesByProject[activeProjectId]?.length ?? 0) : 0

  const handleDragOver = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault()
    if (!isDragging) setIsDragging(true)
  }

  const handleDragLeave = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault()
    if (e.currentTarget.contains(e.relatedTarget as Node)) return
    setIsDragging(false)
  }

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault()
    setIsDragging(false)
    const dropped = Array.from(e.dataTransfer.files || [])
    if (dropped.length > 0) {
      void attachFiles(dropped)
    }
  }

  return (
    <div
      className="h-dvh flex overflow-hidden bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100"
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
    >
      <a
        href="#main-chat"
        className="visually-hidden fixed top-2 left-2 z-50 rounded-lg bg-slate-900 px-3 py-2 text-xs text-white"
      >
        Skip to chat
      </a>

      <Sidebar
        onOpenNewProject={() => setNewProjectOpen(true)}
        onOpenSettings={() => {
          setSettingsTab('general')
          setSettingsOpen(true)
        }}
      />

      <div className="flex-1 flex flex-col min-w-0 relative">
        {/* Header showing configurable BOT / AI name */}
        <header className="h-14 shrink-0 border-b border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 px-4 flex items-center justify-between gap-3">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={toggleSidebar}
              aria-label="Toggle sidebar"
              className="rounded-lg p-2 text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800"
            >
              <PanelLeft className="h-4 w-4" aria-hidden="true" />
            </button>

            <h1 className="text-base font-semibold tracking-tight truncate">{botName}</h1>

            {activeProject && (
              <span className="hidden sm:inline-flex items-center gap-1.5 rounded-full bg-slate-100 dark:bg-slate-800 px-2.5 py-0.5 text-xs text-slate-600 dark:text-slate-300 truncate max-w-[260px]">
                <span className="truncate">{activeProject.name}</span>
                {activeChat && (
                  <>
                    <span aria-hidden="true">/</span>
                    <span className="truncate font-medium text-slate-900 dark:text-slate-100">
                      {activeChat.title}
                    </span>
                  </>
                )}
              </span>
            )}
          </div>

          {activeProject && (
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => {
                  setSettingsTab('memory')
                  setSettingsOpen(true)
                }}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 dark:border-slate-700 px-2.5 py-1.5 text-xs font-medium hover:bg-slate-100 dark:hover:bg-slate-800"
              >
                <Brain className="h-3.5 w-3.5" aria-hidden="true" />
                <span className="hidden sm:inline">Memory</span>
              </button>
              <button
                type="button"
                onClick={() => {
                  setSettingsTab('files')
                  setSettingsOpen(true)
                }}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 dark:border-slate-700 px-2.5 py-1.5 text-xs font-medium hover:bg-slate-100 dark:hover:bg-slate-800"
              >
                <FileStack className="h-3.5 w-3.5" aria-hidden="true" />
                <span>KB Files ({activeFileCount})</span>
              </button>
            </div>
          )}
        </header>

        <main id="main-chat" tabIndex={-1} className="flex-1 flex flex-col min-h-0">
          <MessageList
            onSelectPrompt={(prompt) => {
              if (prompt === 'Turn on Think to research this deeply.') {
                void (async () => {
                  await setActiveThinkMode(true)
                  const msgs = activeChatId ? (messagesByChat[activeChatId] ?? []) : []
                  const lastUser = [...msgs].reverse().find((m) => m.role === 'user')
                  if (lastUser?.content) {
                    await sendMessage(lastUser.content)
                  }
                })()
                return
              }
              void sendMessage(prompt)
            }}
          />
          <Composer inputValue={inputValue} setInputValue={setInputValue} />
        </main>

        {isDragging && (
          <div
            className="absolute inset-0 z-30 flex items-center justify-center bg-blue-600/10 backdrop-blur-[1px] border-2 border-dashed border-blue-500 m-3 rounded-2xl pointer-events-none"
            aria-hidden="true"
          >
            <div className="rounded-2xl bg-white dark:bg-slate-900 px-6 py-4 shadow-lg flex items-center gap-3 text-sm font-medium">
              <UploadCloud className="h-5 w-5 text-blue-600" />
              <span>Drop PNG, JPG, PDF, DOCX, or XLSX files to attach</span>
            </div>
          </div>
        )}
      </div>

      <NewProjectDialog open={newProjectOpen} onClose={() => setNewProjectOpen(false)} />
      <SettingsDialog
        open={settingsOpen}
        initialTab={settingsTab}
        onClose={() => setSettingsOpen(false)}
      />
      <ToastContainer />
    </div>
  )
}
