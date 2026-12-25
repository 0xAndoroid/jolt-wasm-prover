import { ECDSA_TEST_VECTOR, KECCAK_MAX_ITERATIONS, SHA2_MAX_BYTES } from './constants'
import { formatCount, plural } from './format'
import type { ProgramName, ProveInput } from './types'

export interface Inputs {
  sha2: { message: string }
  // As typed: a cleared field stays empty.
  keccak: { message: string; iterations: string }
}

// What a proof covers. Two proofs cover the same thing when both parts match.
export interface Subject {
  message: string
  size: string
}

export const covers = (proved: Subject, current: Subject) =>
  proved.message === current.message && proved.size === current.size

export async function sha256(bytes: Uint8Array<ArrayBuffer>) {
  return new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))
}

const encode = (text: string) => new TextEncoder().encode(text)

export function inputError(program: ProgramName, inputs: Inputs): string | null {
  if (program === 'sha2') {
    const excess = encode(inputs.sha2.message).length - SHA2_MAX_BYTES
    if (excess > 0) {
      return `${plural(excess, 'byte')} too long. The limit is ${formatCount(SHA2_MAX_BYTES)} bytes.`
    }
  }
  if (program === 'keccak') {
    const { iterations } = inputs.keccak
    const n = Number(iterations)
    if (!iterations || !Number.isInteger(n) || n < 1 || n > KECCAK_MAX_ITERATIONS) {
      return `Enter a whole number from 1 to ${KECCAK_MAX_ITERATIONS}.`
    }
  }
  return null
}

export function subjectOf(program: ProgramName, inputs: Inputs): Subject {
  if (program === 'sha2') {
    const { message } = inputs.sha2
    return { message, size: plural(encode(message).length, 'byte') }
  }
  if (program === 'keccak') {
    const { message, iterations } = inputs.keccak
    return { message, size: plural(Number(iterations), 'iteration') }
  }
  return { message: ECDSA_TEST_VECTOR.message, size: '1 signature' }
}

export async function proveInput(program: ProgramName, inputs: Inputs): Promise<ProveInput> {
  if (program === 'sha2') return { program, input: Array.from(encode(inputs.sha2.message)) }
  if (program === 'keccak') {
    const { message, iterations } = inputs.keccak
    const input = Array.from(await sha256(encode(message)))
    return { program, input, numIters: Number(iterations) }
  }
  const { z, r, s, q } = ECDSA_TEST_VECTOR
  return { program, z, r, s, q }
}
