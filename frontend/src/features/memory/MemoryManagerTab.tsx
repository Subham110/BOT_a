import { useCallback, useEffect, useState } from 'react'
import { Brain, Check, Edit2, Trash2, X } from 'lucide-react'
import { api } from '@/api/client'
import { useToastStore } from '@/store/useToastStore'
import { useWorkspaceStore } from '@/store/useWorkspaceStore'
import type { MemoryRecord, MemoryType } from '@/types'

export function MemoryManagerTab() {
  const activeProjectId = useWorkspaceStore((s) => s.activeProjectId)
  const projects = useWorkspaceStore((s) => s.projects)
  const addToast = useToastStore((s) => s.addToast)

  const [memories, setMemories] = useState<MemoryRecord[]>([])
  const [loading, setLoading] = useState(false)
  const [filterType, setFilterType] = useState<MemoryType | 'all'>('all')
  const [editingId, setEditingId] = useState<string | null>(null)
  const [editDraft, setEditDraft] = useState('')

  const activeProject = projects.find((p) => p.id === activeProjectId)

  const fetchMemories = useCallback(async () => {
    if (!activeProjectId) return
    setLoading(true)
    try {
      const list = await api.listMemories(
        activeProjectId,
        filterType === 'all' ? undefined : filterType,
      )
      setMemories(list)
    } catch (err) {
      addToast(err instanceof Error ? err.message : 'Failed to load memories', 'error')
    } finally {
      setLoading(false)
    }
  }, [activeProjectId, filterType, addToast])

  useEffect(() => {
    void fetchMemories()
  }, [fetchMemories])

  if (!activeProject) {
    return (
      <p className="text-sm text-slate-500 dark:text-slate-400">
        Select or create a project to view and manage its long-term memories.
      </p>
    )
  }

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1.5">
          {(['all', 'semantic', 'episodic', 'procedural'] as const).map((t) => (
            <button
              key={t}
              type="button"
              onClick={() => setFilterType(t)}
              className={`rounded-lg px-2.5 py-1 text-xs font-medium capitalize ${
                filterType === t
                  ? 'bg-slate-900 text-white dark:bg-slate-100 dark:text-slate-900'
                  : 'border border-slate-200 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800'
              }`}
            >
              {t}
            </button>
          ))}
        </div>

        {memories.length > 0 && (
          <button
            type="button"
            onClick={async () => {
              await api.clearProjectMemories(activeProject.id)
              setMemories([])
              addToast(`Cleared memories for ${activeProject.name}`, 'info')
            }}
            className="text-xs font-medium text-red-600 dark:text-red-400 hover:underline"
          >
            Forget All
          </button>
        )}
      </div>

      {loading ? (
        <div className="space-y-2">
          <div className="h-12 rounded-lg bg-slate-200 dark:bg-slate-800 animate-pulse" />
          <div className="h-12 rounded-lg bg-slate-200 dark:bg-slate-800 animate-pulse" />
        </div>
      ) : memories.length === 0 ? (
        <div className="rounded-xl border border-slate-200 dark:border-slate-800 p-4 text-center text-xs text-slate-500 dark:text-slate-400">
          <Brain className="h-5 w-5 mx-auto mb-1.5 opacity-60" aria-hidden="true" />
          No saved memories for <strong>{activeProject.name}</strong> yet.
        </div>
      ) : (
        <ul className="divide-y divide-slate-200 dark:divide-slate-800 max-h-72 overflow-y-auto">
          {memories.map((mem) => (
            <li key={mem.id} className="py-2.5 space-y-1.5 text-sm">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2 text-[11px]">
                  <span className="rounded bg-blue-50 dark:bg-blue-950/60 text-blue-700 dark:text-blue-300 px-1.5 py-0.5 font-semibold uppercase">
                    {mem.memory_type}
                  </span>
                  <span className="text-slate-500">
                    conf {Math.round(mem.confidence * 100)}%
                  </span>
                </div>
                <div className="flex items-center gap-1">
                  {editingId === mem.id ? (
                    <>
                      <button
                        type="button"
                        aria-label="Save memory edit"
                        onClick={async () => {
                          try {
                            const updated = await api.updateMemory(mem.id, { content: editDraft })
                            setMemories((prev) =>
                              prev.map((m) => (m.id === mem.id ? updated : m)),
                            )
                            setEditingId(null)
                            addToast('Memory updated', 'success')
                          } catch (err) {
                            addToast(
                              err instanceof Error ? err.message : 'Update failed',
                              'error',
                            )
                          }
                        }}
                        className="rounded p-1 text-emerald-600 hover:bg-emerald-50 dark:hover:bg-emerald-950/50"
                      >
                        <Check className="h-3.5 w-3.5" aria-hidden="true" />
                      </button>
                      <button
                        type="button"
                        aria-label="Cancel memory edit"
                        onClick={() => setEditingId(null)}
                        className="rounded p-1 text-slate-500 hover:bg-slate-100 dark:hover:bg-slate-800"
                      >
                        <X className="h-3.5 w-3.5" aria-hidden="true" />
                      </button>
                    </>
                  ) : (
                    <>
                      <button
                        type="button"
                        aria-label="Edit memory"
                        onClick={() => {
                          setEditingId(mem.id)
                          setEditDraft(mem.content)
                        }}
                        className="rounded p-1 text-slate-500 hover:bg-slate-100 dark:hover:bg-slate-800"
                      >
                        <Edit2 className="h-3.5 w-3.5" aria-hidden="true" />
                      </button>
                      <button
                        type="button"
                        aria-label="Delete memory"
                        onClick={async () => {
                          await api.deleteMemory(mem.id)
                          setMemories((prev) => prev.filter((m) => m.id !== mem.id))
                          addToast('Memory forgotten', 'info')
                        }}
                        className="rounded p-1 text-slate-500 hover:text-red-600 hover:bg-red-50 dark:hover:bg-red-950/50"
                      >
                        <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                      </button>
                    </>
                  )}
                </div>
              </div>

              {editingId === mem.id ? (
                <textarea
                  rows={2}
                  value={editDraft}
                  onChange={(e) => setEditDraft(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 p-2 text-xs"
                />
              ) : (
                <p className="text-xs text-slate-700 dark:text-slate-300 leading-relaxed">
                  {mem.content}
                </p>
              )}
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}
