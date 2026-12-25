import { Field } from './field'
import { EcdsaExample } from './ecdsa-example'
import { KECCAK_MAX_ITERATIONS, SHA2_MAX_BYTES } from '@/lib/constants'
import { formatCount } from '@/lib/format'
import { inputError, subjectOf } from '@/lib/programs'
import type { Inputs } from '@/lib/programs'
import type { ProgramName } from '@/lib/types'

export function ProgramInputs({
  program,
  inputs,
  onChange,
}: {
  program: ProgramName
  inputs: Inputs
  onChange: (inputs: Inputs) => void
}) {
  const error = inputError(program, inputs)
  if (program === 'sha2') {
    return (
      <Field
        id="sha2-message"
        label="Message"
        help={`${subjectOf('sha2', inputs).size} of ${formatCount(SHA2_MAX_BYTES)}`}
        error={error}
      >
        {(control) => (
          <textarea
            {...control}
            className="well"
            rows={3}
            value={inputs.sha2.message}
            onChange={(e) => { onChange({ ...inputs, sha2: { message: e.target.value } }) }}
          />
        )}
      </Field>
    )
  }
  if (program === 'keccak') {
    const { keccak } = inputs
    return (
      <div className="fields">
        <Field
          id="keccak-message"
          label="Message"
          help={
            <>
              Hashed with <span className="name">SHA-256</span> first, then
              with <span className="name">Keccak-256</span> as many times as you choose.
            </>
          }
          error={null}
        >
          {(control) => (
            <input
              {...control}
              className="well"
              type="text"
              value={keccak.message}
              onChange={(e) => { onChange({ ...inputs, keccak: { ...keccak, message: e.target.value } }) }}
            />
          )}
        </Field>
        <Field id="keccak-iters" label="Iterations" help={`1 to ${KECCAK_MAX_ITERATIONS}`} error={error}>
          {(control) => (
            <input
              {...control}
              className="well"
              type="number"
              min={1}
              max={KECCAK_MAX_ITERATIONS}
              value={keccak.iterations}
              onChange={(e) => { onChange({ ...inputs, keccak: { ...keccak, iterations: e.target.value } }) }}
            />
          )}
        </Field>
      </div>
    )
  }
  return <EcdsaExample />
}
