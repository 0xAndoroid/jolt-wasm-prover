import type { PROGRAMS } from './constants'
import type { Subject } from './programs'

export type ProgramName = (typeof PROGRAMS)[number]

export type ProveMode = 'gpu' | 'cpu'

// worker.js `initGpu()` report: 'ok' | 'disabled' | 'unavailable' | 'error: …'
export interface GpuInfo {
  status: string
  features?: string[]
  limits?: Record<string, number>
  reason?: string
  adapter?: { vendor?: string; architecture?: string; device?: string; description?: string }
  selftestMs?: number
  roundtripUs?: number
}

export type Step = 'loading' | 'proving' | 'checking'

export interface Running {
  program: ProgramName
  step: Step
  since: number
}

export interface Problem {
  text: string
  // The text already says why proofs moved to the CPU.
  movedToCpu: boolean
}

export interface LogLine {
  id: number
  text: string
  error: boolean
}

export interface ProgramState {
  // What the current run or its proof covers.
  subject: Subject | null
  // Its `verifierPreprocessing` is exact in the proof shape: the prover emits it
  // for each proof and verification consumes it.
  proof: ProveDone | null
  verdict: { valid: boolean; elapsed: number } | null
  problem: Problem | null
  log: LogLine[]
}

export type ProveInput =
  | { program: 'sha2'; input: number[] }
  // secp256k1 scalars / coordinates as little-endian u64 limbs ('0x…' strings;
  // worker.js maps them through BigInt).
  | { program: 'ecdsa'; z: string[]; r: string[]; s: string[]; q: string[] }
  | { program: 'keccak'; input: number[]; numIters: number }

export type WorkerRequest =
  | { type: 'init'; data: { numThreads: number; cacheBust?: string; gpu?: boolean } }
  | { type: 'set-gpu'; data: { enabled: boolean } }
  | {
      type: 'load-program'
      data: {
        program: ProgramName
        programPreprocessing: ArrayBuffer
        elfBytes: ArrayBuffer
      }
    }
  | { type: 'prove'; data: ProveInput }
  | {
      type: 'verify'
      data: {
        program: ProgramName
        proof: Uint8Array
        programIo: Uint8Array
        verifierPreprocessing: Uint8Array
      }
    }
  | { type: 'get-trace' }
  | { type: 'clear-trace' }

export interface ProveDone {
  type: 'prove-done'
  program: ProgramName
  proof: Uint8Array<ArrayBuffer>
  proofSize: number
  programIo: Uint8Array
  verifierPreprocessing: Uint8Array
  numCycles: number | null
  paddedCycles: number | null
  traceMs: number
  setupMs: number
  proveMs: number
  gpuStatus: string
  gpuCommit: string
  gpuDigitRange: string
  gpuStage2: string
  peakMemory: number | null
  elapsed: number
}

export interface ErrorReply {
  type: 'error'
  request?: WorkerRequest['type']
  error: string
  gpu?: GpuInfo
  trapped?: ProgramName | true
}

export type WorkerResponse =
  | { type: 'init-done'; gpu: GpuInfo }
  | { type: 'gpu-status'; gpu: GpuInfo }
  | { type: 'program-loaded'; program: ProgramName }
  | ProveDone
  | {
      type: 'verify-done'
      program: ProgramName
      valid: boolean
      elapsed: number
    }
  | { type: 'trace'; trace: string }
  | { type: 'trace-cleared' }
  | ErrorReply
