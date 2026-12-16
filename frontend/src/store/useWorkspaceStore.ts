import { create } from 'zustand'
import { api } from '@/api/client'
import type { Chat, DomainType, IngestedFile, Project } from '@/types'

interface WorkspaceState {
  botName: string
  theme: 'light' | 'dark'
  confirmMemoryWrites: boolean
  sidebarOpen: boolean
  loadingWorkspace: boolean

  projects: Project[]
  expandedProjects: Record<string, boolean>
  chatsByProject: Record<string, Chat[]>
  filesByProject: Record<string, IngestedFile[]>
  activeProjectId: string | null
  activeChatId: string | null
  draftThinkMode: boolean
  thinkModeByChat: Record<string, boolean>

  setSidebarOpen: (open: boolean) => void
  toggleSidebar: () => void
  getActiveThinkMode: () => boolean
  setActiveThinkMode: (enabled: boolean) => Promise<void>
  bootstrap: () => Promise<void>
  toggleTheme: () => Promise<void>
  saveSettings: (updates: {
    bot_name?: string
    theme?: 'light' | 'dark'
    confirm_memory_writes?: boolean
  }) => Promise<void>

  selectProject: (projectId: string) => Promise<void>
  toggleProjectExpanded: (projectId: string) => Promise<void>
  createProject: (name: string, domain: DomainType, description?: string) => Promise<Project>
  deleteProject: (projectId: string) => Promise<void>

  selectChat: (projectId: string, chatId: string) => void
  createChat: (projectId?: string) => Promise<Chat>
  deleteChat: (projectId: string, chatId: string) => Promise<void>
  updateChatTitleLocal: (projectId: string, chatId: string, title: string) => void

  refreshProjectFiles: (projectId: string) => Promise<void>
  deleteProjectFile: (projectId: string, fileId: string) => Promise<void>
}

function applyThemeToDom(theme: 'light' | 'dark') {
  document.documentElement.classList.toggle('dark', theme === 'dark')
  const meta = document.querySelector('meta[name="color-scheme"]')
  if (meta) meta.setAttribute('content', theme)
  try {
    localStorage.setItem('bot_a_theme', theme)
  } catch {
    // ignore storage restriction
  }
}

const THINK_STORAGE_PREFIX = 'bot_a_think_mode:'

function readStoredThinkMode(chatId: string): boolean | null {
  try {
    const val = localStorage.getItem(`${THINK_STORAGE_PREFIX}${chatId}`)
    if (val === '1' || val === 'true') return true
    if (val === '0' || val === 'false') return false
    return null
  } catch {
    return null
  }
}

function writeStoredThinkMode(chatId: string, enabled: boolean) {
  try {
    localStorage.setItem(`${THINK_STORAGE_PREFIX}${chatId}`, enabled ? '1' : '0')
  } catch {
    // ignore storage restriction
  }
}

export const useWorkspaceStore = create<WorkspaceState>((set, get) => ({
  botName: 'BOT',
  theme: document.documentElement.classList.contains('dark') ? 'dark' : 'light',
  confirmMemoryWrites: false,
  sidebarOpen: true,
  loadingWorkspace: true,

  projects: [],
  expandedProjects: {},
  chatsByProject: {},
  filesByProject: {},
  activeProjectId: null,
  activeChatId: null,
  draftThinkMode: false,
  thinkModeByChat: {},

  setSidebarOpen: (open) => set({ sidebarOpen: open }),
  toggleSidebar: () => set((s) => ({ sidebarOpen: !s.sidebarOpen })),
  getActiveThinkMode: () => {
    const { activeChatId, thinkModeByChat, draftThinkMode } = get()
    if (!activeChatId) return draftThinkMode
    return thinkModeByChat[activeChatId] ?? false
  },
  setActiveThinkMode: async (enabled) => {
    const chatId = get().activeChatId
    if (!chatId) {
      set({ draftThinkMode: enabled })
      return
    }
    writeStoredThinkMode(chatId, enabled)
    set((s) => ({
      thinkModeByChat: { ...s.thinkModeByChat, [chatId]: enabled },
    }))
    try {
      await api.updateChat(chatId, { think_mode: enabled })
    } catch {
      // localStorage already updated; backend sync retries on next stream
    }
  },

  bootstrap: async () => {
    set({ loadingWorkspace: true })
    try {
      const fetchInitial = async () => {
        const maxAttempts = 8
        for (let attempt = 1; attempt <= maxAttempts; attempt++) {
          try {
            return await Promise.all([api.getSettings(), api.listProjects()])
          } catch (err) {
            const msg = err instanceof Error ? err.message.toLowerCase() : ''
            const transient =
              msg.includes('503') ||
              msg.includes('502') ||
              msg.includes('starting up') ||
              msg.includes('failed to fetch')
            if (!transient || attempt === maxAttempts) {
              throw err
            }
            await new Promise((resolve) => setTimeout(resolve, 1500))
          }
        }
        return Promise.all([api.getSettings(), api.listProjects()])
      }

      const [settings, projects] = await fetchInitial()
      const savedLocal = (() => {
        try {
          return localStorage.getItem('bot_a_theme')
        } catch {
          return null
        }
      })()
      const resolvedTheme =
        savedLocal === 'dark' || savedLocal === 'light' ? savedLocal : settings.theme
      applyThemeToDom(resolvedTheme)
      document.title = `${settings.bot_name} — Universal AI Workspace`

      set({
        botName: settings.bot_name,
        theme: resolvedTheme,
        confirmMemoryWrites: settings.confirm_memory_writes,
        projects,
      })

      if (projects.length > 0) {
        const firstProj = projects[0]
        await get().selectProject(firstProj.id)
      }
    } finally {
      set({ loadingWorkspace: false })
    }
  },

  toggleTheme: async () => {
    const next = get().theme === 'dark' ? 'light' : 'dark'
    applyThemeToDom(next)
    set({ theme: next })
    try {
      await api.updateSettings({ theme: next })
    } catch {
      // keep local preference even if backend call fails
    }
  },

  saveSettings: async (updates) => {
    const updated = await api.updateSettings(updates)
    applyThemeToDom(updated.theme)
    document.title = `${updated.bot_name} — Universal AI Workspace`
    set({
      botName: updated.bot_name,
      theme: updated.theme,
      confirmMemoryWrites: updated.confirm_memory_writes,
    })
  },

  selectProject: async (projectId) => {
    set((s) => ({
      activeProjectId: projectId,
      expandedProjects: { ...s.expandedProjects, [projectId]: true },
    }))
    const [chats, files] = await Promise.all([
      api.listChats(projectId),
      api.listProjectFiles(projectId),
    ])
    set((s) => {
      const currentChatValid = chats.some((c) => c.id === s.activeChatId)
      const mergedThink = { ...s.thinkModeByChat }
      for (const c of chats) {
        const local = readStoredThinkMode(c.id)
        mergedThink[c.id] = local !== null ? local : Boolean(c.think_mode)
      }
      return {
        chatsByProject: { ...s.chatsByProject, [projectId]: chats },
        filesByProject: { ...s.filesByProject, [projectId]: files },
        thinkModeByChat: mergedThink,
        activeChatId: currentChatValid ? s.activeChatId : (chats[0]?.id ?? null),
      }
    })
  },

  toggleProjectExpanded: async (projectId) => {
    const isExpanded = !!get().expandedProjects[projectId]
    if (!isExpanded) {
      await get().selectProject(projectId)
    } else {
      set((s) => ({
        expandedProjects: { ...s.expandedProjects, [projectId]: false },
      }))
    }
  },

  createProject: async (name, domain, description = '') => {
    const created = await api.createProject({ name, domain, description })
    set((s) => ({
      projects: [...s.projects, created],
      expandedProjects: { ...s.expandedProjects, [created.id]: true },
      chatsByProject: { ...s.chatsByProject, [created.id]: [] },
      filesByProject: { ...s.filesByProject, [created.id]: [] },
      activeProjectId: created.id,
      activeChatId: null,
    }))
    return created
  },

  deleteProject: async (projectId) => {
    await api.deleteProject(projectId)
    const remaining = get().projects.filter((p) => p.id !== projectId)
    set((s) => {
      const nextChats = { ...s.chatsByProject }
      const nextFiles = { ...s.filesByProject }
      delete nextChats[projectId]
      delete nextFiles[projectId]
      return {
        projects: remaining,
        chatsByProject: nextChats,
        filesByProject: nextFiles,
        activeProjectId:
          s.activeProjectId === projectId ? (remaining[0]?.id ?? null) : s.activeProjectId,
        activeChatId: s.activeProjectId === projectId ? null : s.activeChatId,
      }
    })
    const nextProj = get().activeProjectId
    if (nextProj) {
      await get().selectProject(nextProj)
    }
  },

  selectChat: (projectId, chatId) => {
    set((s) => ({
      activeProjectId: projectId,
      activeChatId: chatId,
      expandedProjects: { ...s.expandedProjects, [projectId]: true },
    }))
  },

  createChat: async (projectId) => {
    let targetProjectId = projectId ?? get().activeProjectId
    if (!targetProjectId) {
      const proj = await get().createProject('Project 1', 'general')
      targetProjectId = proj.id
    }
    const initialThink = get().activeChatId === null ? get().draftThinkMode : false
    const chat = await api.createChat(targetProjectId, 'New Chat', initialThink)
    writeStoredThinkMode(chat.id, initialThink)
    set((s) => {
      const existing = s.chatsByProject[targetProjectId] ?? []
      return {
        activeProjectId: targetProjectId,
        activeChatId: chat.id,
        draftThinkMode: false,
        thinkModeByChat: { ...s.thinkModeByChat, [chat.id]: initialThink },
        expandedProjects: { ...s.expandedProjects, [targetProjectId]: true },
        chatsByProject: { ...s.chatsByProject, [targetProjectId]: [chat, ...existing] },
      }
    })
    return chat
  },

  deleteChat: async (projectId, chatId) => {
    await api.deleteChat(chatId)
    set((s) => {
      const updated = (s.chatsByProject[projectId] ?? []).filter((c) => c.id !== chatId)
      return {
        chatsByProject: { ...s.chatsByProject, [projectId]: updated },
        activeChatId: s.activeChatId === chatId ? (updated[0]?.id ?? null) : s.activeChatId,
      }
    })
  },

  updateChatTitleLocal: (projectId, chatId, title) => {
    set((s) => ({
      chatsByProject: {
        ...s.chatsByProject,
        [projectId]: (s.chatsByProject[projectId] ?? []).map((c) =>
          c.id === chatId ? { ...c, title } : c,
        ),
      },
    }))
  },

  refreshProjectFiles: async (projectId) => {
    const files = await api.listProjectFiles(projectId)
    set((s) => ({
      filesByProject: { ...s.filesByProject, [projectId]: files },
    }))
  },

  deleteProjectFile: async (projectId, fileId) => {
    await api.deleteFile(fileId)
    set((s) => ({
      filesByProject: {
        ...s.filesByProject,
        [projectId]: (s.filesByProject[projectId] ?? []).filter((f) => f.id !== fileId),
      },
    }))
  },
}))
