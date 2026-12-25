import type { ReactNode } from 'react'
import { EaseHeight } from './ease-height'
import { PROGRAMS } from '@/lib/constants'
import type { ProgramName } from '@/lib/types'

// One view per program. The others wait on the side their tab is on.
export function Views({
  program,
  children,
}: {
  program: ProgramName
  children: (program: ProgramName) => ReactNode
}) {
  const selected = PROGRAMS.indexOf(program)
  return (
    <EaseHeight>
      <div className="views">
        {PROGRAMS.map((p, i) => (
          <div
            key={p}
            className="view"
            data-side={i === selected ? undefined : i < selected ? 'before' : 'after'}
            inert={i !== selected}
          >
            {children(p)}
          </div>
        ))}
      </div>
    </EaseHeight>
  )
}
