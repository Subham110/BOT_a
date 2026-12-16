import {
  ChevronDown,
  ChevronRight,
  FolderKanban,
  FolderPlus,
  MessageSquare,
  MessageSquarePlus,
  Moon,
  Settings,
  Sun,
  Trash2,
  X,
} from 'lucide-react'
import { useToastStore } from '@/store/useToastStore'
import { useWorkspaceStore } from '@/store/useWorkspaceStore'

interface SidebarProps {
  onOpenNewProject: () => void
  onOpenSettings: () => void
}

export function Sidebar({ onOpenNewProject, onOpenSettings }: SidebarProps) {
  const sidebarOpen = useWorkspaceStore((s) => s.sidebarOpen)
  const setSidebarOpen = useWorkspaceStore((s) => s.setSidebarOpen)
  const loadingWorkspace = useWorkspaceStore((s) => s.loadingWorkspace)
  const projects = useWorkspaceStore((s) => s.projects)
  const expandedProjects = useWorkspaceStore((s) => s.expandedProjects)
  const chatsByProject = useWorkspaceStore((s) => s.chatsByProject)
  const activeProjectId = useWorkspaceStore((s) => s.activeProjectId)
  const activeChatId = useWorkspaceStore((s) => s.activeChatId)
  const theme = useWorkspaceStore((s) => s.theme)

  const toggleProjectExpanded = useWorkspaceStore((s) => s.toggleProjectExpanded)
  const selectChat = useWorkspaceStore((s) => s.selectChat)
  const createChat = useWorkspaceStore((s) => s.createChat)
  const deleteProject = useWorkspaceStore((s) => s.deleteProject)
  const deleteChat = useWorkspaceStore((s) => s.deleteChat)
  const toggleTheme = useWorkspaceStore((s) => s.toggleTheme)
  const addToast = useToastStore((s) => s.addToast)

  const handleNewChat = async () => {
    try {
      await createChat()
      if (window.innerWidth < 768) setSidebarOpen(false)
    } catch (err) {
      addToast(err instanceof Error ? err.message : 'Failed to create chat', 'error')
    }
  }

  return (
    <>
      {sidebarOpen && (
        <div
          className="fixed inset-0 z-30 bg-slate-900/40 md:hidden"
          onClick={() => setSidebarOpen(false)}
          aria-hidden="true"
        />
      )}

      <aside
        aria-label="Workspace sidebar"
        className={`fixed md:static inset-y-0 left-0 z-40 flex flex-col w-72 shrink-0 border-r border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 transition-transform duration-200 ${
          sidebarOpen ? 'translate-x-0' : '-translate-x-full md:hidden'
        }`}
      >
        {/* Top action buttons per wireframe: 1. New Project, 2. New Chat */}
        <div className="p-3 space-y-2 border-b border-slate-200 dark:border-slate-800">
          <div className="flex items-center justify-between md:hidden mb-1">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">
              Workspace
            </span>
            <button
              type="button"
              onClick={() => setSidebarOpen(false)}
              aria-label="Close sidebar"
              className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-100 dark:hover:bg-slate-800"
            >
              <X className="h-4 w-4" aria-hidden="true" />
            </button>
          </div>

          <button
            type="button"
            onClick={onOpenNewProject}
            className="w-full flex items-center gap-2.5 rounded-xl border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-800/70 px-3.5 py-2.5 text-sm font-medium hover:bg-slate-100 dark:hover:bg-slate-800 transition-colors"
          >
            <FolderPlus className="h-4 w-4 shrink-0" aria-hidden="true" />
            <span>New Project</span>
          </button>

          <button
            type="button"
            onClick={handleNewChat}
            className="w-full flex items-center gap-2.5 rounded-xl bg-slate-900 text-white dark:bg-slate-100 dark:text-slate-900 px-3.5 py-2.5 text-sm font-medium hover:opacity-90 transition-opacity"
          >
            <MessageSquarePlus className="h-4 w-4 shrink-0" aria-hidden="true" />
            <span>New Chat</span>
          </button>
        </div>

        {/* 3. Expandable Project list -> nested Chat history */}
        <nav
          aria-label="Projects and chat history"
          className="flex-1 overflow-y-auto p-2.5 space-y-1"
        >
          {loadingWorkspace ? (
            <div className="space-y-2 p-2" aria-label="Loading projects">
              <div className="h-9 rounded-lg bg-slate-200 dark:bg-slate-800 animate-pulse" />
              <div className="h-9 rounded-lg bg-slate-200 dark:bg-slate-800 animate-pulse" />
              <div className="h-9 rounded-lg bg-slate-200 dark:bg-slate-800 animate-pulse" />
            </div>
          ) : projects.length === 0 ? (
            <div className="px-3 py-6 text-center text-xs text-slate-500 dark:text-slate-400">
              No projects yet. Click <strong>New Project</strong> to begin.
            </div>
          ) : (
            <ul className="space-y-1">
              {projects.map((proj) => {
                const isExpanded = !!expandedProjects[proj.id]
                const isActiveProj = activeProjectId === proj.id
                const chats = chatsByProject[proj.id] ?? []

                return (
                  <li key={proj.id}>
                    <div
                      className={`group flex items-center rounded-xl transition-colors ${
                        isActiveProj
                          ? 'bg-slate-100 dark:bg-slate-800/90 text-slate-900 dark:text-slate-100'
                          : 'text-slate-700 dark:text-slate-300 hover:bg-slate-100/70 dark:hover:bg-slate-800/50'
                      }`}
                    >
                      <button
                        type="button"
                        aria-expanded={isExpanded}
                        onClick={() => void toggleProjectExpanded(proj.id)}
                        className="flex flex-1 min-w-0 items-center gap-2 px-2.5 py-2 text-left text-sm font-medium"
                      >
                        {isExpanded ? (
                          <ChevronDown className="h-4 w-4 shrink-0 text-slate-500" aria-hidden="true" />
                        ) : (
                          <ChevronRight className="h-4 w-4 shrink-0 text-slate-500" aria-hidden="true" />
                        )}
                        <FolderKanban className="h-4 w-4 shrink-0 text-slate-500" aria-hidden="true" />
                        <span className="truncate">{proj.name}</span>
                      </button>

                      <button
                        type="button"
                        onClick={async (e) => {
                          e.stopPropagation()
                          await deleteProject(proj.id)
                          addToast(`Deleted project "${proj.name}"`, 'info')
                        }}
                        aria-label={`Delete project ${proj.name}`}
                        className="opacity-0 group-hover:opacity-100 focus:opacity-100 rounded-lg p-1.5 mr-1 text-slate-400 hover:text-red-600 dark:hover:text-red-400"
                      >
                        <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                      </button>
                    </div>

                    {isExpanded && (
                      <ul className="mt-1 ml-5 pl-2.5 border-l border-slate-200 dark:border-slate-800 space-y-0.5">
                        {chats.length === 0 ? (
                          <li className="px-2 py-1.5 text-xs text-slate-400">No chats yet</li>
                        ) : (
                          chats.map((c) => {
                            const isActiveChat = activeChatId === c.id
                            return (
                              <li
                                key={c.id}
                                className={`group flex items-center rounded-lg transition-colors ${
                                  isActiveChat
                                    ? 'bg-blue-50 text-blue-700 dark:bg-blue-950/60 dark:text-blue-300 font-medium'
                                    : 'text-slate-600 dark:text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800/60'
                                }`}
                              >
                                <button
                                  type="button"
                                  onClick={() => {
                                    selectChat(proj.id, c.id)
                                    if (window.innerWidth < 768) setSidebarOpen(false)
                                  }}
                                  className="flex flex-1 min-w-0 items-center gap-2 px-2.5 py-1.5 text-left text-xs"
                                >
                                  <MessageSquare className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                                  <span className="truncate">{c.title}</span>
                                </button>
                                <button
                                  type="button"
                                  onClick={async (e) => {
                                    e.stopPropagation()
                                    await deleteChat(proj.id, c.id)
                                  }}
                                  aria-label={`Delete chat ${c.title}`}
                                  className="opacity-0 group-hover:opacity-100 focus:opacity-100 rounded p-1 mr-1 text-slate-400 hover:text-red-600 dark:hover:text-red-400"
                                >
                                  <Trash2 className="h-3 w-3" aria-hidden="true" />
                                </button>
                              </li>
                            )
                          })
                        )}
                      </ul>
                    )}
                  </li>
                )
              })}
            </ul>
          )}
        </nav>

        {/* 4. Bottom controls: Theme toggle (light/dark) and Settings */}
        <div className="p-3 border-t border-slate-200 dark:border-slate-800 flex items-center gap-2">
          <button
            type="button"
            onClick={() => void toggleTheme()}
            aria-pressed={theme === 'dark'}
            className="flex-1 flex items-center justify-center gap-2 rounded-xl border border-slate-300 dark:border-slate-700 px-3 py-2 text-xs font-medium hover:bg-slate-100 dark:hover:bg-slate-800 transition-colors"
          >
            {theme === 'dark' ? (
              <>
                <Sun className="h-4 w-4" aria-hidden="true" />
                <span>Light</span>
              </>
            ) : (
              <>
                <Moon className="h-4 w-4" aria-hidden="true" />
                <span>Theme</span>
              </>
            )}
          </button>

          <button
            type="button"
            onClick={onOpenSettings}
            aria-label="Open settings"
            className="flex items-center justify-center gap-1.5 rounded-xl border border-slate-300 dark:border-slate-700 px-3 py-2 text-xs font-medium hover:bg-slate-100 dark:hover:bg-slate-800 transition-colors"
          >
            <Settings className="h-4 w-4" aria-hidden="true" />
            <span>Settings</span>
          </button>
        </div>
      </aside>
    </>
  )
}
