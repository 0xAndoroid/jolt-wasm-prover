import { PROGRAM_NAMES } from './constants'
import { ProverError } from './prover-error'
import type { Problem, ProgramName, ProveMode, Step } from './types'

const RELOAD_HINT = {
  gpu: 'Reload the page, then choose CPU only.',
  cpu: 'Reload the page to try again. A desktop browser may help.',
}

// These end the session: nothing works until the page is reloaded.
export const crashed = (mode: ProveMode) =>
  `The prover crashed, probably because the browser ran out of memory. ${RELOAD_HINT[mode]}`
export const NOT_STARTED = 'The prover could not start. Reload the page to try again.'
export const STOPPED = 'The prover stopped working. Reload the page to continue.'

export const TIMINGS_FAILED = 'Could not save the timings. Try again.'

const FAILED_STEP: Record<Step, (name: string) => string> = {
  loading: (name) => `Could not start the ${name} program. Try again.`,
  proving: () => 'Could not generate the proof. Try again.',
  checking: () => 'Could not check the proof. Try again.',
}

// What a failed run of `program` tells the visitor.
export function explain(error: unknown, program: ProgramName, step: Step): Problem {
  const name = PROGRAM_NAMES[program]
  const problem = (text: string, movedToCpu = false) => ({ text, movedToCpu })
  if (error instanceof ProverError) {
    // worker.js reports the GPU with the error once it has given up on it for this session.
    if (error.reply.gpu) return problem('The GPU stopped responding. Try again: proofs now run on the CPU.', true)
    if (step === 'proving' && /gpu/i.test(error.message)) {
      return problem('The GPU stopped responding. Try again, or choose CPU only.')
    }
  } else if (step === 'loading') {
    return problem(`Could not download the ${name} program. Check your connection and try again.`)
  }
  return problem(FAILED_STEP[step](name))
}
