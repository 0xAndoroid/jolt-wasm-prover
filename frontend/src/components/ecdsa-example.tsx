import { useState } from 'react'
import { ChevronIcon } from './icons'
import { ECDSA_TEST_VECTOR } from '@/lib/constants'

const beHex = (limbs: string[]) =>
  limbs
    .toReversed()
    .map((l) => l.slice(2).padStart(16, '0'))
    .join('')

const { message, z, r, s, q } = ECDSA_TEST_VECTOR
const VALUES = [
  { label: 'Signature', parts: [['r', beHex(r)], ['s', beHex(s)]] },
  { label: 'Public key', parts: [['x', beHex(q.slice(0, 4))], ['y', beHex(q.slice(4, 8))]] },
] as const

function HashRow({ label, parts }: (typeof VALUES)[number]) {
  const [open, setOpen] = useState(false)
  return (
    <button type="button" className="row" aria-expanded={open} onClick={() => { setOpen(!open) }}>
      <span className="label">{label}</span>
      <span className="row-values">
        {parts.map(([name, value]) => (
          <span key={name} className="hash">
            <span className="hash-name">{name}</span>
            <span>{open ? value : `${value.slice(0, 8)}…${value.slice(-8)}`}</span>
          </span>
        ))}
      </span>
      <ChevronIcon />
    </button>
  )
}

export function EcdsaExample() {
  return (
    <div className="example">
      <p>
        A fixed example. The proof shows that this signature is valid for this message. With a
        wrong signature the proof would not verify.
      </p>
      <div className="rows">
        <div className="row">
          <span className="label">Message</span>
          <span>{message}</span>
        </div>
        {VALUES.map((row) => (
          <HashRow key={row.label} {...row} />
        ))}
      </div>
    </div>
  )
}

export function EcdsaNotes() {
  return (
    <>
      <p>
        Message hash (<span className="name">SHA-256</span>): <span className="mono">{beHex(z)}</span>
      </p>
      <p>
        Field multiplication and division on the secp256k1 curve run through Jolt’s built-in
        operations (<span className="mono name">jolt-inlines-secp256k1</span>).
      </p>
    </>
  )
}
