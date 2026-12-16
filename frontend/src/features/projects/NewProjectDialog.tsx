import { useState, type FormEvent } from 'react'
import { NativeDialog } from '@/components/NativeDialog'
import { useToastStore } from '@/store/useToastStore'
import { useWorkspaceStore } from '@/store/useWorkspaceStore'
import type { DomainType } from '@/types'

interface NewProjectDialogProps {
  open: boolean
  onClose: () => void
}

export function NewProjectDialog({ open, onClose }: NewProjectDialogProps) {
  const createProject = useWorkspaceStore((s) => s.createProject)
  const addToast = useToastStore((s) => s.addToast)

  const [name, setName] = useState('')
  const [domain, setDomain] = useState<DomainType>('general')
  const [description, setDescription] = useState('')
  const [submitting, setSubmitting] = useState(false)

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault()
    if (!name.trim() || submitting) return
    setSubmitting(true)
    try {
      const proj = await createProject(name.trim(), domain, description.trim())
      addToast(`Created project "${proj.name}"`, 'success')
      setName('')
      setDescription('')
      setDomain('general')
      onClose()
    } catch (err) {
      addToast(err instanceof Error ? err.message : 'Failed to create project', 'error')
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <NativeDialog open={open} onClose={onClose} title="New Project">
      <form onSubmit={handleSubmit} className="space-y-4">
        <div>
          <label htmlFor="project-name-input" className="block text-sm font-medium mb-1">
            Project Name
          </label>
          <input
            id="project-name-input"
            type="text"
            required
            autoFocus
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="e.g., Research Workspace, App Architecture, or Case Review"
            className="w-full rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 px-3 py-2 text-sm"
          />
        </div>

        <div>
          <label htmlFor="project-domain-select" className="block text-sm font-medium mb-1">
            Primary Knowledge Domain
          </label>
          <select
            id="project-domain-select"
            value={domain}
            onChange={(e) => setDomain(e.target.value as DomainType)}
            className="w-full rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 px-3 py-2 text-sm"
          >
            <option value="general">General (Any Topic / All Domains)</option>
            <option value="legal">Advocate / Legal Cases</option>
            <option value="banking">Banking &amp; Compliance</option>
            <option value="finance">Finance &amp; Accounting</option>
          </select>
        </div>

        <div>
          <label htmlFor="project-desc-input" className="block text-sm font-medium mb-1">
            Description (optional)
          </label>
          <textarea
            id="project-desc-input"
            rows={2}
            value={description}
            onChange={(e) => setDescription(e.target.value)}
            placeholder="Project goal, topic scope, or context..."
            className="w-full rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 px-3 py-2 text-sm"
          />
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
            disabled={!name.trim() || submitting}
            className="rounded-lg bg-slate-900 text-white dark:bg-slate-100 dark:text-slate-900 px-4 py-2 text-sm font-medium hover:opacity-90 disabled:opacity-50"
          >
            {submitting ? 'Creating...' : 'Create Project'}
          </button>
        </div>
      </form>
    </NativeDialog>
  )
}
