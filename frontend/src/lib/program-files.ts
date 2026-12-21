import { CACHE_BUST } from './constants.ts'
import type { ProgramName } from './types'

async function fetchFile(file: string) {
  const response = await fetch(`./${file}?${CACHE_BUST}`)
  if (!response.ok) throw new Error(`Failed to load ${file}`)
  return response.arrayBuffer()
}

export function fetchProgramFiles(name: ProgramName) {
  return Promise.all([fetchFile(`${name}_program.bin`), fetchFile(`${name}.elf`)])
}
