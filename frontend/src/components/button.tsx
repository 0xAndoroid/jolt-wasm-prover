import type { ReactNode, Ref } from 'react'

// An unavailable button keeps its focus, so it is marked and ignores presses
// instead of being `disabled`.
export function Button({
  filled = false,
  working = false,
  unavailable = false,
  className,
  onPress,
  children,
  ref,
}: {
  filled?: boolean
  working?: boolean
  unavailable?: boolean
  className?: string
  onPress: () => void
  children: ReactNode
  ref?: Ref<HTMLButtonElement>
}) {
  const inert = working || unavailable
  return (
    <button
      ref={ref}
      type="button"
      className={`button ${className ?? ''}`}
      data-filled={filled || undefined}
      data-working={working || undefined}
      aria-disabled={inert}
      onClick={() => { if (!inert) onPress() }}
    >
      {children}
    </button>
  )
}
