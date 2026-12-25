import { useEffect, useState } from 'react'
import type { ReactNode } from 'react'
import { CheckIcon, CrossIcon, UncheckedIcon, WorkingIcon } from './icons'
import { proofMode } from '@/hooks/use-prover'
import { MODE_NAMES, PROGRAM_NAMES } from '@/lib/constants'
import { formatCount, formatKilobytes, formatMegabytes, formatSeconds, seconds } from '@/lib/format'
import { covers } from '@/lib/programs'
import type { Subject } from '@/lib/programs'
import type { ProgramName, ProgramState, ProveDone, Running, Step } from '@/lib/types'

function Elapsed({ since }: { since: number }) {
  const [tenths, setTenths] = useState(0)

  useEffect(() => {
    let frame = requestAnimationFrame(function tick() {
      setTenths(Math.max(0, Math.floor((performance.now() - since) / 100)))
      frame = requestAnimationFrame(tick)
    })
    return () => { cancelAnimationFrame(frame) }
  }, [since])

  return (tenths / 10).toFixed(1)
}

// Some messages show nothing on the page: spaces, line breaks, invisible characters.
function nameOf(message: string) {
  if (!message) return 'Empty message'
  return /^[\s\p{Cc}\p{Default_Ignorable_Code_Point}]+$/u.test(message) ? 'Blank message' : message
}

function Figures({ proof }: { proof: ProveDone }) {
  const figures = [
    ['Proof size', formatKilobytes(proof.proofSize)],
    ['Cycles', proof.numCycles === null ? null : formatCount(proof.numCycles)],
    ['Peak memory', proof.peakMemory === null ? null : formatMegabytes(proof.peakMemory)],
  ] as const
  return (
    <dl className="figures">
      {figures.map(([label, value]) => value !== null && (
        <div key={label}>
          <dt className="label">{label}</dt>
          <dd>{value}</dd>
        </div>
      ))}
    </dl>
  )
}

function heading(
  step: Step | null,
  { proof, verdict }: ProgramState,
  current: Subject,
  subject: Subject,
  name: string,
): { icon: ReactNode; title: string; quiet?: boolean } {
  if (step) {
    const title = { loading: 'Loading the program', proving: `Proving ${name}`, checking: 'Checking the proof' }[step]
    return { icon: <WorkingIcon />, title }
  }
  if (proof && !covers(subject, current)) {
    const changed = subject.message === current.message ? 'input' : 'message'
    return { icon: <UncheckedIcon />, title: `This result is for the previous ${changed}`, quiet: true }
  }
  if (!verdict) return { icon: <UncheckedIcon />, title: 'Proof generated' }
  return verdict.valid
    ? { icon: <CheckIcon />, title: 'Proof is valid' }
    : { icon: <CrossIcon />, title: 'Proof is not valid' }
}

export function Result({
  program,
  state,
  running,
  ended,
  current,
}: {
  program: ProgramName
  state: ProgramState
  running: Running | null
  ended: boolean
  current: Subject
}) {
  const { subject, proof, verdict, problem } = state
  const active = running?.program === program ? running : null

  if (!subject || (!proof && !active)) {
    if (ended || problem) return null
    return <p className="empty">Generate a proof to see its time, size and result.</p>
  }

  const { icon, title, quiet } = heading(active?.step ?? null, state, current, subject, PROGRAM_NAMES[program])
  return (
    <div className="result" data-quiet={quiet}>
      <div className="result-head">
        {icon}
        <h2>{title}</h2>
        {proof && <span className="badge">{MODE_NAMES[proofMode(proof)]}</span>}
      </div>
      <p className="subject">
        <span className="subject-message" dir="auto">{nameOf(subject.message)}</span>
        <span className="subject-size">· {subject.size}</span>
      </p>
      <p className="label">Total time</p>
      <p className="total">
        {proof && seconds(proof.elapsed)}
        {!proof && (active?.step === 'proving' ? <Elapsed since={active.since} /> : '0.0')}
        <span className="unit"> s</span>
      </p>
      {proof && (
        <div className="arrival">
          <Figures proof={proof} />
          <p className="parts">
            <span>Trace: {formatSeconds(proof.traceMs)}</span>
            <span>Setup: {formatSeconds(proof.setupMs)}</span>
            <span>Proving: {formatSeconds(proof.proveMs)}</span>
            {verdict && <span className="arrival">Checked in {formatSeconds(verdict.elapsed)}</span>}
          </p>
        </div>
      )}
    </div>
  )
}
