import { useState } from 'react'
import { CheckCircle2, ChevronDown, ChevronRight, Circle, Loader2 } from 'lucide-react'
import type { ExecutionMode, ResearchSource, ResearchTodo } from '@/types'

interface ResearchProgressPanelProps {
  isStreaming: boolean
  mode?: ExecutionMode
  todos: ResearchTodo[]
  sources?: ResearchSource[]
  activityMessage?: string | null
  elapsedSec?: number
}

export function ResearchProgressPanel({
  isStreaming,
  mode = 'research',
  todos,
  activityMessage,
}: ResearchProgressPanelProps) {
  const [expanded, setExpanded] = useState(isStreaming)

  if (!isStreaming) {
    return null
  }

  const isRagOnly = mode === 'fast'
  const headerLabel = isRagOnly ? 'Analyzing files...' : 'Research progress'

  return (
    <div className="mb-3 rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/80 dark:bg-slate-900/60 overflow-hidden text-xs">
      <button
        type="button"
        aria-expanded={expanded}
        onClick={() => setExpanded((prev) => !prev)}
        className="w-full flex items-center justify-between gap-2 px-3.5 py-2 text-left hover:bg-slate-100/70 dark:hover:bg-slate-800/60 transition-colors"
      >
        <div className="flex items-center gap-2 min-w-0">
          <Loader2 className="h-3.5 w-3.5 text-blue-600 dark:text-blue-400 animate-spin shrink-0" aria-hidden="true" />
          <span className="font-semibold text-slate-800 dark:text-slate-200 truncate">
            {headerLabel}
          </span>
          {activityMessage && (
            <span className="text-slate-500 dark:text-slate-400 truncate hidden sm:inline">
              — {activityMessage}
            </span>
          )}
        </div>

        <div className="flex items-center gap-2 shrink-0 text-slate-500 dark:text-slate-400">
          {expanded ? (
            <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
          ) : (
            <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
          )}
        </div>
      </button>

      {expanded && (
        <div className="px-3.5 pb-3 pt-1 border-t border-slate-200/80 dark:border-slate-800 space-y-2">
          {activityMessage && (
            <p className="text-[11px] text-blue-700 dark:text-blue-300 sm:hidden">
              {activityMessage}
            </p>
          )}

          {todos.length > 0 && (
            <ul className="space-y-1 pt-1">
              {todos.map((todo) => (
                <li key={todo.id} className="flex items-start gap-2 text-slate-700 dark:text-slate-300">
                  {todo.status === 'done' ? (
                    <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600 dark:text-emerald-400 shrink-0 mt-0.5" aria-hidden="true" />
                  ) : todo.status === 'running' ? (
                    <Loader2 className="h-3.5 w-3.5 text-blue-600 dark:text-blue-400 animate-spin shrink-0 mt-0.5" aria-hidden="true" />
                  ) : (
                    <Circle className="h-3.5 w-3.5 text-slate-400 shrink-0 mt-0.5" aria-hidden="true" />
                  )}
                  <span className={todo.status === 'done' ? 'text-slate-500 dark:text-slate-400' : ''}>
                    {todo.question}
                  </span>
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
    </div>
  )
}
