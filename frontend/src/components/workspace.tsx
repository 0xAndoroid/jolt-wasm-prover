import { useState } from 'react'
import { ProgramCard } from './program-card'
import { ResultCard } from './result-card'
import { Segmented } from './segmented'
import type { Prover } from '@/hooks/use-prover'
import { PROGRAMS, PROGRAM_NAMES } from '@/lib/constants'
import type { Inputs } from '@/lib/programs'
import type { ProgramName } from '@/lib/types'

export function Workspace({ prover }: { prover: Prover }) {
  const [program, setProgram] = useState<ProgramName>('sha2')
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
        onChange={setProgram}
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
