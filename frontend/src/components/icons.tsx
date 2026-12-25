import type { ReactNode } from 'react'

function Icon({ name, children }: { name: string; children: ReactNode }) {
  return (
    <svg className="icon" data-icon={name} viewBox="0 0 20 20" aria-hidden="true">
      {children}
    </svg>
  )
}

export const ChevronIcon = () => (
  <Icon name="chevron">
    <path d="M6 8l4 4 4-4" />
  </Icon>
)

export const CheckIcon = () => (
  <Icon name="check">
    <circle cx="10" cy="10" r="8" />
    <path d="M6.5 10.5l2.4 2.4 4.6-5.2" />
  </Icon>
)

export const CrossIcon = () => (
  <Icon name="cross">
    <circle cx="10" cy="10" r="8" />
    <path d="M7.3 7.3l5.4 5.4M12.7 7.3l-5.4 5.4" />
  </Icon>
)

export const AlertIcon = () => (
  <Icon name="alert">
    <circle cx="10" cy="10" r="8" />
    <path d="M10 6v4.6M10 13.6v.1" />
  </Icon>
)

export const UncheckedIcon = () => (
  <Icon name="unchecked">
    <circle cx="10" cy="10" r="8" />
  </Icon>
)

export const WorkingIcon = () => (
  <Icon name="working">
    <circle className="icon-track" cx="10" cy="10" r="8" />
    <path d="M10 2a8 8 0 0 1 8 8" />
  </Icon>
)
