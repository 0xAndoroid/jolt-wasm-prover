import { useRef } from 'react'
import { Button } from './button'
import { EaseHeight } from './ease-height'
import { ProgramInputs } from './inputs'
import { Segmented } from './segmented'
import { Views } from './views'
import type { Prover } from '@/hooks/use-prover'
import { MODE_NAMES, PROGRAM_NAMES } from '@/lib/constants'
import { covers, inputError, subjectOf } from '@/lib/programs'
import type { Inputs } from '@/lib/programs'
import type { ProgramName, Step } from '@/lib/types'

const WORKING: Record<Step, string> = {
  loading: 'Loading…',
  proving: 'Proving…',
  checking: 'Checking…',
}

export function ProgramCard({
  prover,
  program,
  inputs,
  onInputsChange,
}: {
  prover: Prover
  program: ProgramName
  inputs: Inputs
  onInputsChange: (inputs: Inputs) => void
}) {
  const { session, running, ended } = prover
  const { subject, proof, verdict, problem } = prover.programs[program]
  const primary = useRef<HTMLButtonElement>(null)

  const step = running?.program === program ? running.step : null
  const blocked = session !== 'ready' || running !== null || ended !== null
  const verifiable = proof && subject && covers(subject, subjectOf(program, inputs)) ? proof : null
  const generate = () => { void prover.generate(program, inputs) }

  const waitingFor = running && !step ? PROGRAM_NAMES[running.program] : null
  // The result card may already say it.
  const gpuNote = ended || problem?.movedToCpu ? null : prover.gpuNote

  return (
    <section className="card" aria-label="Program">
      <Views program={program}>
        {(p) => <ProgramInputs program={p} inputs={inputs} onChange={onInputsChange} />}
      </Views>
      <div className="actions">
        {verifiable ? (
          <Button
            ref={primary}
            className="primary verify-btn"
            filled={!verdict}
            working={step !== null}
            unavailable={blocked}
            onPress={() => { void prover.verify(program, verifiable) }}
          >
            {step ? WORKING[step] : 'Verify proof'}
          </Button>
        ) : (
          <Button
            ref={primary}
            className="primary prove-btn"
            filled
            working={step !== null}
            unavailable={blocked || inputError(program, inputs) !== null}
            onPress={generate}
          >
            {step ? WORKING[step] : 'Generate proof'}
          </Button>
        )}
        {verifiable && (
          <Button
            className="prove-btn"
            unavailable={blocked}
            onPress={() => {
              // This button goes away while the first one shows the progress.
              primary.current?.focus()
              generate()
            }}
          >
            Generate again
          </Button>
        )}
        <Segmented
          label="Prover mode"
          options={[
            { value: 'gpu', label: MODE_NAMES.gpu, unavailable: blocked || prover.gpuNote !== null },
            { value: 'cpu', label: MODE_NAMES.cpu, unavailable: blocked },
          ]}
          value={prover.mode}
          onChange={prover.setMode}
        />
      </div>
      <EaseHeight>
        {(waitingFor ?? gpuNote) && (
          <div className="action-notes">
            {waitingFor && <p className="help">Waiting for <span className="name">{waitingFor}</span> to finish.</p>}
            {gpuNote && <p className="help">{gpuNote}</p>}
          </div>
        )}
      </EaseHeight>
    </section>
  )
}
