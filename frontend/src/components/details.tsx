import type { ReactNode } from 'react'
import { Button } from './button'
import { ChevronIcon } from './icons'
import { TIMINGS_FAILED } from '@/lib/problems'
import type { LogLine } from '@/lib/types'

export function Details({
  open,
  onToggle,
  log,
  timings,
  unavailable,
  onDownload,
  children,
}: {
  open: boolean
  onToggle: () => void
  log: LogLine[]
  timings: 'idle' | 'saving' | 'failed'
  unavailable: boolean
  onDownload: () => void
  children: ReactNode
}) {
  return (
    <div className="details">
      <button
        type="button"
        className="button details-toggle"
        aria-expanded={open}
        aria-controls="details"
        onClick={onToggle}
      >
        Details
        <ChevronIcon />
      </button>
      <div id="details" className="details-body" inert={!open}>
        <div>
          <div className="notes">{children}</div>
          <pre className="output">
            {log.map(({ id, text, error }) => (
              <span key={id} data-error={error || undefined}>{text}{'\n'}</span>
            ))}
          </pre>
          <div className="details-actions">
            <Button className="trace-btn" working={timings === 'saving'} unavailable={unavailable} onPress={onDownload}>
              {timings === 'saving' ? 'Preparing timings…' : 'Download timings'}
            </Button>
            {timings === 'failed' && <p className="help" data-error>{TIMINGS_FAILED}</p>}
          </div>
        </div>
      </div>
    </div>
  )
}
