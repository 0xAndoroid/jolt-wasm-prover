import type { ReactNode } from 'react'

export function Field({
  id,
  label,
  help,
  error,
  children,
}: {
  id: string
  label: string
  help: ReactNode
  error: string | null
  children: (control: { 'id': string; 'aria-describedby': string; 'aria-invalid': boolean }) => ReactNode
}) {
  return (
    <div className="field">
      <label className="label" htmlFor={id}>{label}</label>
      {children({ id, 'aria-describedby': `${id}-help`, 'aria-invalid': error !== null })}
      <p id={`${id}-help`} className="help" data-error={error !== null || undefined}>{error ?? help}</p>
    </div>
  )
}
