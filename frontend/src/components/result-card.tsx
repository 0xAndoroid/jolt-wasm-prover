import { useState } from 'react'
import { Details } from './details'
import { EcdsaNotes } from './ecdsa-example'
import { Result } from './result'
import { Trouble } from './trouble'
import { Views } from './views'
import { proofMode } from '@/hooks/use-prover'
import type { Prover } from '@/hooks/use-prover'
import { subjectOf } from '@/lib/programs'
import type { Inputs } from '@/lib/programs'
import type { ProgramName } from '@/lib/types'

export function ResultCard({
  prover,
  program,
  inputs,
}: {
  prover: Prover
  program: ProgramName
  inputs: Inputs
}) {
  const [open, setOpen] = useState(false)
  const { session, ended, programs, gpu, gpuNote } = prover
  const { proof, log } = programs[program]

  return (
    <section
      className="card"
      aria-label="Result"
      data-proof-mode={proof ? proofMode(proof) : undefined}
    >
      <Views program={program}>
        {(p) => (
          <>
            <Result
              program={p}
              state={programs[p]}
              running={prover.running}
              ended={ended !== null}
              current={subjectOf(p, inputs)}
            />
            <Trouble ended={ended} problem={programs[p].problem} />
          </>
        )}
      </Views>
      <Details
        open={open}
        onToggle={() => { setOpen(!open) }}
        log={log}
        timings={prover.timings}
        unavailable={session === 'starting' || ended !== null}
        onDownload={() => { void prover.downloadTimings(program) }}
      >
        {program === 'ecdsa' && <EcdsaNotes />}
        {gpuNote && <p>GPU unavailable: {gpu?.reason ?? gpu?.status}</p>}
      </Details>
    </section>
  )
}
