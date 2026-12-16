import { Fragment, type ReactNode, useId, useState } from 'react'
import {
  Check,
  Copy,
  Download,
  ShieldAlert,
} from 'lucide-react'
import type { ResponseBlock } from '@/types'

const GENERIC_BULLET_TITLES = new Set(['details', 'key points', 'summary'])
const STEP_PREFIX_RE = /^\s*\d+[\.\)\:]\s+/
const THINK_ESCALATION_TEXT = 'Turn on Think to research this deeply.'

function cleanSummaryText(raw: string): string {
  const s = String(raw ?? '').trim()
  if (s.startsWith('{"blocks":[')) {
    try {
      const parsed = JSON.parse(s) as { blocks?: unknown[] }
      if (Array.isArray(parsed.blocks)) {
        return parsed.blocks
          .map((item) =>
            typeof item === 'string'
              ? item.replace(/^(?:\*\*)?Summary(?:\*\*)?:\s*/i, '').trim()
              : '',
          )
          .filter(Boolean)
          .join('\n\n')
      }
    } catch {
      return s.replace(/^\{"blocks":\["?/, '').replace(/"?\]\}$/, '').replace(/\\n/g, '\n')
    }
  }
  return s
}

function renderInlineSegment(text: string): ReactNode[] {
  const tokenRe = /(\*\*[^*\n]+?\*\*|`[^`\n]+?`|\*[^*\n]+?\*|\[[^\]\n]+\]\(https?:\/\/[^\s)]+\))/g
  const nodes: ReactNode[] = []
  let lastIdx = 0
  let match: RegExpExecArray | null

  while ((match = tokenRe.exec(text)) !== null) {
    if (match.index > lastIdx) {
      nodes.push(text.slice(lastIdx, match.index))
    }
    const token = match[0]
    if (token.startsWith('**') && token.endsWith('**')) {
      nodes.push(
        <strong key={match.index} className="font-semibold text-slate-900 dark:text-slate-100">
          {token.slice(2, -2)}
        </strong>,
      )
    } else if (token.startsWith('`') && token.endsWith('`')) {
      nodes.push(
        <code
          key={match.index}
          className="rounded bg-slate-100 dark:bg-slate-800 px-1.5 py-0.5 font-mono text-[13px] text-slate-800 dark:text-slate-200"
        >
          {token.slice(1, -1)}
        </code>,
      )
    } else if (token.startsWith('*') && token.endsWith('*')) {
      nodes.push(<em key={match.index}>{token.slice(1, -1)}</em>)
    } else if (token.startsWith('[')) {
      const linkMatch = /^\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)$/.exec(token)
      if (linkMatch) {
        nodes.push(
          <a
            key={match.index}
            href={linkMatch[2]}
            target="_blank"
            rel="noopener noreferrer"
            className="text-blue-600 dark:text-blue-400 underline underline-offset-2 hover:opacity-80"
          >
            {linkMatch[1]}
          </a>,
        )
      } else {
        nodes.push(token)
      }
    }
    lastIdx = tokenRe.lastIndex
  }

  if (lastIdx < text.length) {
    nodes.push(text.slice(lastIdx))
  }
  return nodes
}

function renderFormattedText(
  raw: string,
  opts: { autoBoldLeadIn?: boolean } = {},
): ReactNode {
  const value = String(raw ?? '')
  if (value.includes('```')) {
    const parts = value.split(/(```[\s\S]*?```)/g)
    return (
      <div className="space-y-2">
        {parts.map((part, idx) => {
          if (part.startsWith('```') && part.endsWith('```')) {
            const inner = part.replace(/^```[^\n]*\n?/, '').replace(/\n?```$/, '')
            return (
              <pre
                key={idx}
                className="overflow-x-auto rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-900 text-slate-100 px-3.5 py-2.5 text-xs font-mono leading-relaxed"
              >
                <code>{inner}</code>
              </pre>
            )
          }
          if (!part.trim()) return null
          return <span key={idx}>{renderInlineSegment(part)}</span>
        })}
      </div>
    )
  }

  if (opts.autoBoldLeadIn && !value.includes('**')) {
    const colonMatch = /^([^:\n]{2,55}):(\s+.+)$/.exec(value)
    if (colonMatch && !/^https?$/i.test(colonMatch[1].trim())) {
      return (
        <Fragment>
          <strong className="font-semibold text-slate-900 dark:text-slate-100">
            {colonMatch[1]}:
          </strong>
          {renderInlineSegment(colonMatch[2])}
        </Fragment>
      )
    }
  }

  return <Fragment>{renderInlineSegment(value)}</Fragment>
}

function escapeCsvCell(value: string): string {
  const s = String(value ?? '')
  if (/[",\n\r]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`
  }
  return s
}

function TableBlockView({
  block,
}: {
  block: Extract<ResponseBlock, { type: 'table' }>
}) {
  const [copied, setCopied] = useState(false)
  const captionId = useId()

  const handleCopy = async () => {
    const header = `| ${block.columns.join(' | ')} |`
    const sep = `| ${block.columns.map(() => '---').join(' | ')} |`
    const body = block.rows.map((r) => `| ${r.join(' | ')} |`).join('\n')
    try {
      await navigator.clipboard.writeText(`${header}\n${sep}\n${body}`)
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1800)
    } catch {
      // clipboard unavailable
    }
  }

  const handleExportCsv = () => {
    const lines = [
      block.columns.map(escapeCsvCell).join(','),
      ...block.rows.map((row) =>
        block.columns.map((_, i) => escapeCsvCell(row[i] ?? '')).join(','),
      ),
    ]
    const blob = new Blob([lines.join('\r\n')], { type: 'text/csv;charset=utf-8;' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `${(block.title || 'table_export').toLowerCase().replace(/[^a-z0-9]+/g, '_')}.csv`
    a.click()
    URL.revokeObjectURL(url)
  }

  return (
    <div className="rounded-xl border border-slate-200 dark:border-slate-800 overflow-hidden bg-slate-50/50 dark:bg-slate-950/40">
      <div className="flex items-center justify-between gap-2 px-3 py-2 border-b border-slate-200 dark:border-slate-800 bg-slate-100/70 dark:bg-slate-800/60">
        <span id={captionId} className="text-xs font-semibold text-slate-700 dark:text-slate-200">
          {block.title || 'Data Table'}
        </span>
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => void handleCopy()}
            className="inline-flex items-center gap-1 rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 px-2 py-1 text-[11px] font-medium hover:bg-slate-100 dark:hover:bg-slate-800"
          >
            {copied ? (
              <>
                <Check className="h-3 w-3 text-emerald-600" aria-hidden="true" />
                <span>Copied</span>
              </>
            ) : (
              <>
                <Copy className="h-3 w-3" aria-hidden="true" />
                <span>Copy</span>
              </>
            )}
          </button>
          <button
            type="button"
            onClick={handleExportCsv}
            className="inline-flex items-center gap-1 rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 px-2 py-1 text-[11px] font-medium hover:bg-slate-100 dark:hover:bg-slate-800"
          >
            <Download className="h-3 w-3" aria-hidden="true" />
            <span>Export CSV</span>
          </button>
        </div>
      </div>

      <div
        tabIndex={0}
        role="region"
        aria-labelledby={captionId}
        className="overflow-x-auto max-h-80"
      >
        <table className="w-full text-left text-xs border-collapse">
          <thead className="sticky top-0 bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-200">
            <tr>
              {block.columns.map((col, idx) => (
                <th
                  key={`${col}-${idx}`}
                  scope="col"
                  className="px-3 py-2 font-semibold border-b border-slate-200 dark:border-slate-700 whitespace-nowrap"
                >
                  {col}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
            {block.rows.map((row, rIdx) => (
              <tr key={rIdx} className="hover:bg-slate-100/60 dark:hover:bg-slate-800/40">
                {block.columns.map((_, cIdx) => (
                  <td key={cIdx} className="px-3 py-2 align-top text-slate-700 dark:text-slate-300">
                    {row[cIdx] ?? ''}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

export function ResponseBlocks({
  blocks,
  onSelectSuggestion,
}: {
  blocks: ResponseBlock[]
  onSelectSuggestion?: (prompt: string) => void
  showConfidence?: boolean
}) {
  if (!blocks || blocks.length === 0) return null

  return (
    <div className="space-y-3">
      {blocks.map((block, idx) => {
        switch (block.type) {
          case 'summary':
            return (
              <div
                key={idx}
                className="text-[15px] leading-[1.65] text-slate-800 dark:text-slate-200 whitespace-pre-line"
              >
                {renderFormattedText(cleanSummaryText(block.text))}
              </div>
            )

          case 'bullets': {
            const cleanTitle =
              block.title && !GENERIC_BULLET_TITLES.has(block.title.trim().toLowerCase())
                ? block.title.trim()
                : null
            return (
              <div key={idx} className="space-y-2">
                {cleanTitle && (
                  <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                    {cleanTitle}
                  </h3>
                )}
                <ul className="list-disc pl-6 space-y-2 text-[15px] leading-[1.65] text-slate-800 dark:text-slate-200 marker:text-slate-300 dark:marker:text-slate-600">
                  {block.items.map((item, i) => (
                    <li key={i}>{renderFormattedText(item, { autoBoldLeadIn: true })}</li>
                  ))}
                </ul>
              </div>
            )
          }

          case 'table':
            return <TableBlockView key={idx} block={block} />

          case 'comparison':
            return (
              <div key={idx} className="space-y-2.5">
                {block.title && (
                  <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                    {block.title}
                  </h3>
                )}
                <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
                  {block.options.map((opt, oIdx) => (
                    <div
                      key={oIdx}
                      className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/50 p-3 space-y-2"
                    >
                      <p className="text-sm font-semibold">{opt.name}</p>
                      {opt.attributes && Object.keys(opt.attributes).length > 0 && (
                        <dl className="grid grid-cols-2 gap-x-2 gap-y-1 text-xs border-y border-slate-200 dark:border-slate-800 py-1.5">
                          {Object.entries(opt.attributes).map(([k, v]) => (
                            <div key={k}>
                              <dt className="text-slate-500 dark:text-slate-400">{k}</dt>
                              <dd className="font-medium">{v}</dd>
                            </div>
                          ))}
                        </dl>
                      )}
                      {opt.pros.length > 0 && (
                        <div>
                          <p className="text-[11px] font-semibold text-emerald-700 dark:text-emerald-400">
                            Pros
                          </p>
                          <ul className="list-disc pl-4 text-xs space-y-0.5">
                            {opt.pros.map((p, pi) => (
                              <li key={pi}>{p}</li>
                            ))}
                          </ul>
                        </div>
                      )}
                      {opt.cons.length > 0 && (
                        <div>
                          <p className="text-[11px] font-semibold text-red-700 dark:text-red-400">
                            Cons
                          </p>
                          <ul className="list-disc pl-4 text-xs space-y-0.5">
                            {opt.cons.map((c, ci) => (
                              <li key={ci}>{c}</li>
                            ))}
                          </ul>
                        </div>
                      )}
                    </div>
                  ))}
                </div>
                {block.verdict && (
                  <div className="rounded-xl border border-emerald-200 dark:border-emerald-900 bg-emerald-50/70 dark:bg-emerald-950/40 px-3 py-2 text-xs">
                    <span className="font-semibold">Verdict: </span>
                    {block.verdict}
                  </div>
                )}
              </div>
            )

          case 'steps':
            return (
              <div key={idx} className="space-y-2">
                {block.title && (
                  <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                    {block.title}
                  </h3>
                )}
                <ol className="space-y-2 text-[15px] leading-[1.65] text-slate-800 dark:text-slate-200">
                  {block.steps.map((step, sIdx) => {
                    const cleanStep = String(step).replace(STEP_PREFIX_RE, '').trim()
                    return (
                      <li key={sIdx} className="flex items-start gap-2.5">
                        <span className="mt-1 inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-amber-100 text-amber-800 dark:bg-amber-900/50 dark:text-amber-300 text-[11px] font-semibold">
                          {sIdx + 1}
                        </span>
                        <span>{renderFormattedText(cleanStep, { autoBoldLeadIn: true })}</span>
                      </li>
                    )
                  })}
                </ol>
              </div>
            )

          case 'citations':
            return null

          case 'confidence':
            return null

          case 'suggestions': {
            const actionItems = block.items.filter((s) => s === THINK_ESCALATION_TEXT)
            if (!actionItems.length) return null
            return (
              <div key={idx} className="pt-1 flex flex-wrap gap-1.5">
                {actionItems.map((suggestion, sIdx) => (
                  <button
                    key={sIdx}
                    type="button"
                    onClick={() => onSelectSuggestion?.(suggestion)}
                    className="rounded-full border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-800 px-3 py-1 text-xs font-medium text-slate-700 dark:text-slate-200 hover:border-blue-500 hover:text-blue-600 dark:hover:text-blue-300 transition-colors text-left"
                  >
                    {suggestion}
                  </button>
                ))}
              </div>
            )
          }

          case 'disclaimer':
            return (
              <div
                key={idx}
                className="flex items-start gap-2 rounded-lg bg-slate-100 dark:bg-slate-800/70 px-3 py-2 text-[11px] text-slate-600 dark:text-slate-400"
              >
                <ShieldAlert className="h-3.5 w-3.5 shrink-0 mt-0.5" aria-hidden="true" />
                <span>{block.text}</span>
              </div>
            )

          default:
            return null
        }
      })}
    </div>
  )
}
