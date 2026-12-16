import { useState } from 'react'
import { Check, Edit3, ShieldAlert, X } from 'lucide-react'
import type { InterruptPayload, ResumeDecision } from '@/types'

interface ApprovalCardProps {
  interrupt: InterruptPayload
  disabled?: boolean
  onDecision: (decision: ResumeDecision) => void
}

const CATEGORY_LABELS: Record<string, string> = {
  sensitive_web_search: 'Sensitive Web Search Review',
  low_confidence_or_conflict: 'Conflicting Sources Review',
  high_stakes_recommendation: 'Legal / Financial Recommendation Review',
  memory_write: 'Long-Term Memory Write Approval',
}

export function ApprovalCard({ interrupt, disabled, onDecision }: ApprovalCardProps) {
  const [editing, setEditing] = useState(false)
  const [draft, setDraft] = useState(interrupt.editable_content || '')

  const label = CATEGORY_LABELS[interrupt.category] || 'Human Approval Required'

  return (
    <div
      role="region"
      aria-label="Human approval required"
      className="rounded-2xl border-2 border-amber-400/80 dark:border-amber-600/70 bg-amber-50/70 dark:bg-amber-950/30 p-4 space-y-3 shadow-sm"
    >
      <div className="flex items-start gap-2.5">
        <ShieldAlert
          className="h-5 w-5 shrink-0 text-amber-600 dark:text-amber-400 mt-0.5"
          aria-hidden="true"
        />
        <div className="min-w-0 flex-1">
          <span className="inline-block rounded-full bg-amber-200/80 dark:bg-amber-900/80 px-2.5 py-0.5 text-[11px] font-semibold text-amber-900 dark:text-amber-200">
            {label}
          </span>
          <p className="mt-1.5 text-sm font-semibold text-slate-900 dark:text-slate-100">
            {interrupt.reason}
          </p>
          {interrupt.reasoning && (
            <p className="mt-1 text-xs text-slate-600 dark:text-slate-300">
              {interrupt.reasoning}
            </p>
          )}
        </div>
      </div>

      {interrupt.sources && interrupt.sources.length > 0 && (
        <div className="text-xs">
          <p className="font-semibold text-slate-700 dark:text-slate-300 mb-1">Sources:</p>
          <div className="flex flex-wrap gap-1.5">
            {interrupt.sources.map((src, i) => (
              <span
                key={i}
                className="rounded-md border border-amber-300 dark:border-amber-800 bg-white dark:bg-slate-900 px-2 py-0.5 text-xs"
              >
                {src}
              </span>
            ))}
          </div>
        </div>
      )}

      {editing ? (
        <div className="space-y-1.5">
          <label htmlFor="hitl-edit-box" className="block text-xs font-medium">
            Edit proposed content before resuming:
          </label>
          <textarea
            id="hitl-edit-box"
            rows={4}
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            className="w-full rounded-xl border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 p-2.5 text-sm"
          />
        </div>
      ) : (
        interrupt.editable_content && (
          <div className="rounded-xl border border-amber-200 dark:border-amber-900/70 bg-white/90 dark:bg-slate-900/80 p-3 text-xs text-slate-800 dark:text-slate-200 whitespace-pre-wrap">
            {interrupt.editable_content}
          </div>
        )
      )}

      <div className="flex flex-wrap items-center gap-2 pt-1">
        {editing ? (
          <>
            <button
              type="button"
              disabled={disabled}
              onClick={() => onDecision({ action: 'edit', edited_content: draft })}
              className="inline-flex items-center gap-1.5 rounded-xl bg-blue-600 text-white px-3.5 py-1.5 text-xs font-semibold hover:bg-blue-700 disabled:opacity-50"
            >
              <Check className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Save Edit &amp; Resume</span>
            </button>
            <button
              type="button"
              disabled={disabled}
              onClick={() => setEditing(false)}
              className="rounded-xl border border-slate-300 dark:border-slate-700 px-3 py-1.5 text-xs font-medium hover:bg-slate-100 dark:hover:bg-slate-800"
            >
              Cancel Edit
            </button>
          </>
        ) : (
          <>
            <button
              type="button"
              disabled={disabled}
              onClick={() => onDecision({ action: 'approve' })}
              className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 text-white px-3.5 py-1.5 text-xs font-semibold hover:bg-emerald-700 disabled:opacity-50"
            >
              <Check className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Approve</span>
            </button>
            <button
              type="button"
              disabled={disabled}
              onClick={() => setEditing(true)}
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 px-3.5 py-1.5 text-xs font-semibold hover:bg-slate-100 dark:hover:bg-slate-800 disabled:opacity-50"
            >
              <Edit3 className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Edit</span>
            </button>
            <button
              type="button"
              disabled={disabled}
              onClick={() => onDecision({ action: 'reject' })}
              className="inline-flex items-center gap-1.5 rounded-xl bg-red-600 text-white px-3.5 py-1.5 text-xs font-semibold hover:bg-red-700 disabled:opacity-50"
            >
              <X className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Reject</span>
            </button>
          </>
        )}
      </div>
    </div>
  )
}
