import { useCallback, useEffect, useRef, useState } from 'react'
import { CACHE_BUST, MODE_NAMES, MODE_STORAGE_KEY, PROGRAMS, PROGRAM_NAMES } from '@/lib/constants'
import {
  formatCount,
  formatKilobytes,
  formatMegabytes,
  formatMillis,
  formatSeconds,
  formatSteps,
  hex,
} from '@/lib/format'
import { NOT_STARTED, STOPPED, TIMINGS_FAILED, crashed, explain } from '@/lib/problems'
import { fetchProgramFiles } from '@/lib/program-files'
import { ProverError } from '@/lib/prover-error'
import { proveInput, sha256, subjectOf } from '@/lib/programs'
import type { Inputs } from '@/lib/programs'
import type {
  GpuInfo,
  ProgramName,
  ProgramState,
  ProveDone,
  ProveMode,
  Running,
  Step,
  WorkerResponse,
} from '@/lib/types'
import { WorkerClient } from '@/lib/worker-client'

type Session = 'unsupported' | 'starting' | 'ready' | 'switching'

interface ProverState {
  session: Session
  // Set once the prover is dead: why, and that the page has to be reloaded.
  ended: string | null
  running: Running | null
  programs: Record<ProgramName, ProgramState>
  gpu: GpuInfo | null
  // The GPU passed its self-test at some point in this session.
  gpuWorked: boolean
  // null until the first GPU check ends.
  mode: ProveMode | null
  timings: 'idle' | 'saving' | 'failed'
  // For screen readers: the last step, result or problem.
  announcement: string
}

const EMPTY: ProgramState = { subject: null, proof: null, verdict: null, problem: null, log: [] }

export const proofMode = (proof: ProveDone): ProveMode => (proof.gpuStatus === 'ok' ? 'gpu' : 'cpu')

function gpuState(prev: ProverState, gpu: GpuInfo): Pick<ProverState, 'gpu' | 'gpuWorked' | 'mode'> {
  const ok = gpu.status === 'ok'
  return { gpu, gpuWorked: prev.gpuWorked || ok, mode: ok ? 'gpu' : 'cpu' }
}

// Why proofs run on the CPU although nobody chose it.
function noteOf({ gpu, gpuWorked }: ProverState): string | null {
  if (!gpu || gpu.status === 'ok' || gpu.status === 'disabled') return null
  if (gpuWorked) return 'The GPU stopped responding, so proofs run on the CPU.'
  if (gpu.status === 'unavailable') return 'No GPU access in this browser, so proofs run on the CPU.'
  return 'The GPU failed its test in this browser, so proofs run on the CPU.'
}

function patchProgram(prev: ProverState, program: ProgramName, patch: Partial<ProgramState>) {
  return { ...prev.programs, [program]: { ...prev.programs[program], ...patch } }
}

function proofLog(proof: ProveDone): string[] {
  const stage = (name: string, json: string) =>
    json ? [`${name}: ${formatMillis((JSON.parse(json) as { total_ms: number }).total_ms)}`] : []
  return [
    `Proof generated in ${formatSeconds(proof.elapsed)}`,
    `Trace: ${formatSeconds(proof.traceMs)}`,
    `Akita setup: ${formatSeconds(proof.setupMs)}`,
    `Proving: ${formatSeconds(proof.proveMs)}`,
    `Mode: ${MODE_NAMES[proofMode(proof)]}`,
    ...stage('Commit', proof.gpuCommit),
    ...stage('Digit range', proof.gpuDigitRange),
    ...stage('Stage 2', proof.gpuStage2),
    ...(proof.numCycles == null ? [] : [`RISC-V cycles: ${formatCount(proof.numCycles)}`]),
    ...(proof.paddedCycles == null ? [] : [`Padded trace length: ${formatSteps(proof.paddedCycles)}`]),
    `Proof size: ${formatKilobytes(proof.proofSize)}`,
    ...(proof.peakMemory == null ? [] : [`Peak memory: ${formatMegabytes(proof.peakMemory)}`]),
  ]
}

function save(trace: string) {
  const url = URL.createObjectURL(new Blob([trace], { type: 'application/json' }))
  const a = document.createElement('a')
  a.href = url
  a.download = `jolt-timings-${Date.now()}.json`
  a.click()
  URL.revokeObjectURL(url)
}

export type Prover = ReturnType<typeof useProver>

export function useProver() {
  const [state, setState] = useState<ProverState>({
    session: crossOriginIsolated ? 'starting' : 'unsupported',
    ended: null,
    running: null,
    programs: { sha2: EMPTY, keccak: EMPTY, ecdsa: EMPTY },
    gpu: null,
    gpuWorked: false,
    mode: null,
    timings: 'idle',
    announcement: '',
  })
  const clientRef = useRef<WorkerClient | null>(null)

  const log = useCallback((program: ProgramName, text: string, error = false) => {
    setState((prev) => {
      const lines = prev.programs[program].log
      return {
        ...prev,
        programs: patchProgram(prev, program, { log: [...lines, { id: lines.length, text, error }] }),
      }
    })
    console.log(`[${program}] ${text}`)
  }, [])

  // No restart: terminating worker.js also terminates its GPU proxy, which
  // crashes WebKit (see dropDeadProxy in worker.js).
  const die = useCallback(
    (failed: readonly ProgramName[], error: string, reasonOf: (prev: ProverState) => string) => {
      clientRef.current?.markDead()
      clientRef.current = null
      for (const program of failed) log(program, `Error: ${error}`, true)
      setState((prev) => {
        const ended = reasonOf(prev)
        return { ...prev, ended, running: null, timings: 'idle', announcement: ended }
      })
    },
    [log],
  )

  const handleMessage = useCallback(
    (msg: WorkerResponse) => {
      if (!clientRef.current) return
      if (msg.type === 'init-done' || msg.type === 'gpu-status') {
        setState((prev) => ({
          ...prev,
          session: msg.type === 'init-done' || prev.session === 'switching' ? 'ready' : prev.session,
          ...gpuState(prev, msg.gpu),
        }))
      }
      if (msg.type === 'error') {
        die(PROGRAMS, msg.error, (prev) => {
          if (msg.trapped) return crashed(prev.mode ?? 'gpu')
          return prev.session === 'starting' ? NOT_STARTED : STOPPED
        })
      }
    },
    [die],
  )

  useEffect(() => {
    if (!crossOriginIsolated) return () => {}

    const client = new WorkerClient(handleMessage)
    clientRef.current = client
    client.init({
      numThreads: Math.min(navigator.hardwareConcurrency || 6, 8),
      cacheBust: CACHE_BUST,
      gpu: localStorage.getItem(MODE_STORAGE_KEY) !== 'cpu',
    })
    return () => {
      clientRef.current = null
      client.terminate()
    }
  }, [handleMessage])

  // Runs one job of `program` and reports whatever stops it on that program.
  const run = useCallback(
    async (
      program: ProgramName,
      patch: Partial<ProgramState>,
      job: (client: WorkerClient, enter: (step: Step, announcement: string) => void) => Promise<void>,
    ) => {
      const client = clientRef.current
      if (!client) return
      await client.exclusive(async () => {
        let current: Step = 'loading'
        setState((prev) => ({
          ...prev,
          programs: patchProgram(prev, program, { ...patch, verdict: null, problem: null }),
        }))
        try {
          await job(client, (step, announcement) => {
            current = step
            setState((prev) => ({
              ...prev,
              running: { program, step, since: performance.now() },
              announcement,
            }))
          })
        } catch (error) {
          if (clientRef.current !== client) return
          const text = error instanceof Error ? error.message : String(error)
          if (error instanceof ProverError && error.reply.trapped) {
            die([program], text, (prev) => crashed(prev.mode ?? 'gpu'))
            return
          }
          log(program, `Error: ${text}`, true)
          const gpu = error instanceof ProverError ? error.reply.gpu : undefined
          const problem = explain(error, program, current)
          setState((prev) => ({
            ...prev,
            ...(gpu && gpuState(prev, gpu)),
            running: null,
            programs: patchProgram(prev, program, { problem }),
            announcement: problem.text,
          }))
        }
      })
    },
    [die, log],
  )

  const generate = useCallback(
    (program: ProgramName, inputs: Inputs) => {
      const name = PROGRAM_NAMES[program]
      const subject = subjectOf(program, inputs)
      return run(program, { subject, proof: null }, async (client, enter) => {
        if (!client.loaded.has(program)) {
          enter('loading', 'Loading the program')
          log(program, 'Loading the program')
          const [data, elf] = await fetchProgramFiles(program)
          if (clientRef.current !== client) return
          log(program, `Program data: ${formatKilobytes(data.byteLength)}`)
          log(program, `Guest ELF: ${formatKilobytes(elf.byteLength)}`)
          await client.run(
            { type: 'load-program', data: { program, programPreprocessing: data, elfBytes: elf } },
            [data, elf],
          )
          if (clientRef.current !== client) return
          client.loaded.add(program)
          log(program, 'Program loaded')
        }

        enter('proving', `Proving ${name}`)
        log(program, `\nProving ${name} (${subject.size})`)
        const data = await proveInput(program, inputs)
        if (clientRef.current !== client) return
        const proof = await client.run({ type: 'prove', data })
        if (clientRef.current !== client) return
        const proofHash = hex(await sha256(proof.proof))
        if (clientRef.current !== client) return
        setState((prev) => ({
          ...prev,
          running: null,
          programs: patchProgram(prev, program, { proof }),
          announcement: `Proof generated in ${formatSeconds(proof.elapsed)}`,
        }))
        for (const line of proofLog(proof)) log(program, line)
        log(program, `Proof file hash: ${proofHash}`)
      })
    },
    [log, run],
  )

  const verify = useCallback(
    (program: ProgramName, proof: ProveDone) =>
      run(program, {}, async (client, enter) => {
        enter('checking', 'Checking the proof')
        log(program, '\nChecking the proof')
        const { valid, elapsed } = await client.run({
          type: 'verify',
          data: {
            program,
            proof: proof.proof,
            programIo: proof.programIo,
            verifierPreprocessing: proof.verifierPreprocessing,
          },
        })
        if (clientRef.current !== client) return
        const result = valid ? 'Proof is valid' : 'Proof is not valid'
        setState((prev) => ({
          ...prev,
          running: null,
          programs: patchProgram(prev, program, { verdict: { valid, elapsed } }),
          announcement: result,
        }))
        log(program, `Checked in ${formatSeconds(elapsed)}`)
        log(program, result)
      }),
    [log, run],
  )

  const downloadTimings = useCallback(
    async (program: ProgramName) => {
      const client = clientRef.current
      const pending = client?.trace()
      if (!client || !pending) return
      setState((prev) => ({ ...prev, timings: 'saving' }))
      try {
        const trace = await pending
        if (clientRef.current !== client) return
        save(trace)
        setState((prev) => ({ ...prev, timings: 'idle' }))
      } catch (error) {
        if (clientRef.current !== client) return
        log(program, `Error: ${error instanceof Error ? error.message : String(error)}`, true)
        setState((prev) => ({ ...prev, timings: 'failed', announcement: TIMINGS_FAILED }))
      }
    },
    [log],
  )

  const setMode = useCallback((mode: ProveMode) => {
    if (!clientRef.current?.setGpu(mode === 'gpu')) return
    localStorage.setItem(MODE_STORAGE_KEY, mode)
    setState((prev) => ({ ...prev, session: 'switching', mode }))
  }, [])

  return { ...state, gpuNote: noteOf(state), generate, verify, downloadTimings, setMode }
}
