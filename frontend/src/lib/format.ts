const count = new Intl.NumberFormat('en-US')
const fixed = new Intl.NumberFormat('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })
const SUPERSCRIPTS = '⁰¹²³⁴⁵⁶⁷⁸⁹'

export const formatCount = (n: number) => count.format(n)
export const seconds = (ms: number) => fixed.format(ms / 1000)
export const formatSeconds = (ms: number) => `${seconds(ms)} s`
export const formatMillis = (ms: number) => `${count.format(Math.round(ms))} ms`
export const formatKilobytes = (bytes: number) => `${fixed.format(bytes / 1024)} KB`
export const formatMegabytes = (bytes: number) => `${count.format(Math.round(bytes / 1024 / 1024))} MB`

export const plural = (n: number, noun: string) => `${count.format(n)} ${noun}${n === 1 ? '' : 's'}`

export function formatSteps(steps: number) {
  const exponent = String(Math.log2(steps)).replaceAll(/\d/g, (d) => SUPERSCRIPTS[Number(d)] ?? d)
  return `${count.format(steps)} steps (2${exponent})`
}

export const hex = (bytes: Uint8Array) =>
  Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('')
