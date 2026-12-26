import { useState, useSyncExternalStore } from 'react'
import { ProgramCard } from './program-card'
import { ResultCard } from './result-card'
import { Segmented } from './segmented'
import type { Prover } from '@/hooks/use-prover'
import { PROGRAMS, PROGRAM_NAMES } from '@/lib/constants'
import type { Inputs } from '@/lib/programs'
import type { ProgramName } from '@/lib/types'

function subscribeToProgram(notify: () => void) {
  // A second keypress can arrive before the queued hashchange event.
  window.addEventListener('popstate', notify)
  window.addEventListener('hashchange', notify)
  return () => {
    window.removeEventListener('popstate', notify)
    window.removeEventListener('hashchange', notify)
  }
}

function currentProgram(): ProgramName {
  const name = window.location.hash.slice(1)
  return PROGRAMS.find((program) => program === name) ?? 'sha2'
}

export function Workspace({ prover }: { prover: Prover }) {
  const program = useSyncExternalStore(subscribeToProgram, currentProgram)
  const [inputs, setInputs] = useState<Inputs>({
    sha2: { message: 'Hello, world!' },
    keccak: { message: 'Hello, world!', iterations: '3' },
  })
  const panelId = `page-${program}`

  return (
    <>
      <Segmented
        label="Program"
        options={PROGRAMS.map((value) => ({
          value,
          label: PROGRAM_NAMES[value],
          running: prover.running?.program === value,
        }))}
        value={program}
        onChange={(next) => {
          if (next !== program) window.location.hash = next
        }}
        panel={{ id: panelId, tabId: (value) => `tab-${value}` }}
      />
      <div id={panelId} className="workspace" role="tabpanel" aria-labelledby={`tab-${program}`}>
        <ProgramCard prover={prover} program={program} inputs={inputs} onInputsChange={setInputs} />
        <ResultCard prover={prover} program={program} inputs={inputs} />
      </div>
      <output className="visually-hidden">{prover.announcement}</output>
    </>
  )
}
