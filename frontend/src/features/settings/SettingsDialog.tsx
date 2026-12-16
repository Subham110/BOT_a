import { useEffect, useState, type FormEvent } from 'react'
import { AlertTriangle, FileText, RotateCw, Trash2 } from 'lucide-react'
import { api } from '@/api/client'
import { NativeDialog } from '@/components/NativeDialog'
import { MemoryManagerTab } from '@/features/memory/MemoryManagerTab'
import { useToastStore } from '@/store/useToastStore'
import { useWorkspaceStore } from '@/store/useWorkspaceStore'

interface SettingsDialogProps {
  open: boolean
  initialTab?: 'general' | 'files' | 'memory'
  onClose: () => void
}

export function SettingsDialog({ open, initialTab = 'general', onClose }: SettingsDialogProps) {
  const botName = useWorkspaceStore((s) => s.botName)
  const theme = useWorkspaceStore((s) => s.theme)
  const saveSettings = useWorkspaceStore((s) => s.saveSettings)

  const activeProjectId = useWorkspaceStore((s) => s.activeProjectId)
  const projects = useWorkspaceStore((s) => s.projects)
  const filesByProject = useWorkspaceStore((s) => s.filesByProject)
  const deleteProjectFile = useWorkspaceStore((s) => s.deleteProjectFile)
  const refreshProjectFiles = useWorkspaceStore((s) => s.refreshProjectFiles)

  const addToast = useToastStore((s) => s.addToast)

  const [tab, setTab] = useState<'general' | 'files' | 'memory'>(initialTab)
  const [draftName, setDraftName] = useState(botName)
  const [draftTheme, setDraftTheme] = useState<'light' | 'dark'>(theme)
  const [saving, setSaving] = useState(false)

  useEffect(() => {
    if (open) {
      setTab(initialTab)
      setDraftName(botName)
      setDraftTheme(theme)
      if (activeProjectId) {
        void refreshProjectFiles(activeProjectId)
      }
    }
  }, [open, initialTab, botName, theme, activeProjectId, refreshProjectFiles])

  const activeProject = projects.find((p) => p.id === activeProjectId)
  const projectFiles = activeProjectId ? (filesByProject[activeProjectId] ?? []) : []
  const hasPendingFiles = projectFiles.some((f) => f.status === 'queued' || f.status === 'processing')

  useEffect(() => {
    if (!open || tab !== 'files' || !activeProjectId || !hasPendingFiles) return
    const timer = window.setInterval(() => {
      void refreshProjectFiles(activeProjectId)
    }, 1500)
    return () => window.clearInterval(timer)
  }, [open, tab, activeProjectId, hasPendingFiles, refreshProjectFiles])

  const handleSave = async (e: FormEvent) => {
    e.preventDefault()
    if (!draftName.trim() || saving) return
    setSaving(true)
    try {
      await saveSettings({
        bot_name: draftName.trim(),
        theme: draftTheme,
      })
      addToast('Settings saved', 'success')
      onClose()
    } catch (err) {
      addToast(err instanceof Error ? err.message : 'Failed to save settings', 'error')
    } finally {
      setSaving(false)
    }
  }

  return (
    <NativeDialog open={open} onClose={onClose} title="Settings" maxWidthClass="max-w-xl">
      <div className="mb-4 flex gap-2 border-b border-slate-200 dark:border-slate-800 pb-2">
        <button
          type="button"
          onClick={() => setTab('general')}
          className={`rounded-lg px-3 py-1.5 text-sm font-medium ${
            tab === 'general'
              ? 'bg-slate-900 text-white dark:bg-slate-100 dark:text-slate-900'
              : 'text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800'
          }`}
        >
          Workspace &amp; AI
        </button>
        <button
          type="button"
          onClick={() => setTab('files')}
          className={`rounded-lg px-3 py-1.5 text-sm font-medium ${
            tab === 'files'
              ? 'bg-slate-900 text-white dark:bg-slate-100 dark:text-slate-900'
              : 'text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800'
          }`}
        >
          KB Files ({projectFiles.length})
        </button>
        <button
          type="button"
          onClick={() => setTab('memory')}
          className={`rounded-lg px-3 py-1.5 text-sm font-medium ${
            tab === 'memory'
              ? 'bg-slate-900 text-white dark:bg-slate-100 dark:text-slate-900'
              : 'text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800'
          }`}
        >
          Memory
        </button>
      </div>

      {tab === 'memory' ? (
        <MemoryManagerTab />
      ) : tab === 'general' ? (
        <form onSubmit={handleSave} className="space-y-4">
          <div>
            <label htmlFor="bot-name-input" className="block text-sm font-medium mb-1">
              AI / Bot Display Name
            </label>
            <input
              id="bot-name-input"
              type="text"
              required
              value={draftName}
              onChange={(e) => setDraftName(e.target.value)}
              placeholder="BOT"
              className="w-full rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 px-3 py-2 text-sm"
            />
          </div>

          <div>
            <label htmlFor="theme-select" className="block text-sm font-medium mb-1">
              Theme
            </label>
            <select
              id="theme-select"
              value={draftTheme}
              onChange={(e) => setDraftTheme(e.target.value as 'light' | 'dark')}
              className="w-full rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 px-3 py-2 text-sm"
            >
              <option value="light">Light</option>
              <option value="dark">Dark</option>
            </select>
          </div>

          <div className="flex justify-end gap-2 pt-2">
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg border border-slate-300 dark:border-slate-700 px-3.5 py-2 text-sm font-medium hover:bg-slate-100 dark:hover:bg-slate-800"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={saving || !draftName.trim()}
              className="rounded-lg bg-slate-900 text-white dark:bg-slate-100 dark:text-slate-900 px-4 py-2 text-sm font-medium hover:opacity-90 disabled:opacity-50"
            >
              {saving ? 'Saving...' : 'Save Settings'}
            </button>
          </div>
        </form>
      ) : (
        <div className="space-y-3">
          {!activeProject ? (
            <p className="text-sm text-slate-500 dark:text-slate-400">
              Select or create a project to manage its knowledge base files.
            </p>
          ) : projectFiles.length === 0 ? (
            <p className="text-sm text-slate-500 dark:text-slate-400">
              No files uploaded to <strong>{activeProject.name}</strong> yet. Use the{' '}
              <code>+</code> button or drag-and-drop in the chat composer to upload PDF, DOCX, XLSX,
              or PNG/JPG files.
            </p>
          ) : (
            <ul className="divide-y divide-slate-200 dark:divide-slate-800 max-h-72 overflow-y-auto">
              {projectFiles.map((f) => (
                <li key={f.id} className="flex items-center justify-between gap-3 py-2.5 text-sm">
                  <div className="min-w-0 flex items-center gap-2.5">
                    <FileText className="h-4 w-4 shrink-0 text-slate-500" aria-hidden="true" />
                    <div className="min-w-0">
                      <p className="truncate font-medium">{f.file_name}</p>
                      <p className="text-xs text-slate-500 dark:text-slate-400">
                        {f.domain} &middot; {f.chunk_count} chunks &middot;{' '}
                        <span
                          className={
                            f.status === 'ready'
                              ? 'text-emerald-600 dark:text-emerald-400'
                              : f.status === 'failed'
                                ? 'text-red-600 dark:text-red-400'
                                : 'text-amber-600 dark:text-amber-400 font-mono'
                          }
                        >
                          {f.status === 'queued' || f.status === 'processing'
                            ? `${f.stage || f.status} ${f.progress ?? 0}%`
                            : f.status}
                        </span>
                        {f.injection_flagged && (
                          <span className="ml-1.5 inline-flex items-center gap-1 text-amber-600 dark:text-amber-400">
                            <AlertTriangle className="h-3 w-3" aria-hidden="true" /> sanitized
                          </span>
                        )}
                      </p>
                      {(f.status === 'queued' || f.status === 'processing') && (
                        <div className="mt-1 h-1 w-full rounded-full bg-slate-200 dark:bg-slate-800 overflow-hidden">
                          <div
                            className="h-full bg-amber-500 transition-all duration-300"
                            style={{ width: `${Math.max(0, Math.min(100, f.progress ?? 0))}%` }}
                          />
                        </div>
                      )}
                      {f.error_message && (
                        <p className="mt-0.5 text-[11px] text-red-600 dark:text-red-400 truncate">
                          {f.error_message}
                        </p>
                      )}
                    </div>
                  </div>
                  <div className="flex items-center gap-1 shrink-0">
                    {f.status === 'failed' && (
                      <button
                        type="button"
                        onClick={async () => {
                          try {
                            await api.retryFile(f.id)
                            await refreshProjectFiles(activeProject.id)
                            addToast(`Retrying ${f.file_name}`, 'info')
                          } catch (err) {
                            addToast(err instanceof Error ? err.message : 'Retry failed', 'error')
                          }
                        }}
                        aria-label={`Retry ${f.file_name}`}
                        className="rounded-lg p-1.5 text-slate-500 hover:bg-blue-50 hover:text-blue-600 dark:hover:bg-blue-950/50 dark:hover:text-blue-400"
                      >
                        <RotateCw className="h-4 w-4" aria-hidden="true" />
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={async () => {
                        await deleteProjectFile(activeProject.id, f.id)
                        addToast(`Removed ${f.file_name}`, 'info')
                      }}
                      aria-label={`Delete ${f.file_name}`}
                      className="rounded-lg p-1.5 text-slate-500 hover:bg-red-50 hover:text-red-600 dark:hover:bg-red-950/50 dark:hover:text-red-400"
                    >
                      <Trash2 className="h-4 w-4" aria-hidden="true" />
                    </button>
                  </div>
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
    </NativeDialog>
  )
}
