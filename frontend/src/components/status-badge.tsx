import type { Prover } from '@/hooks/use-prover'

const STATUS = {
  loading: 'Loading',
  ready: 'Ready',
  proving: 'Working',
  error: 'Error',
}

function statusOf({ ended, running, session }: Prover): keyof typeof STATUS {
  if (ended) return 'error'
  if (running) return 'proving'
  return session === 'ready' ? 'ready' : 'loading'
}

export function StatusBadge({ prover }: { prover: Prover }) {
  const status = statusOf(prover)
  return (
    <span id="status" className={`badge ${status}`}>
      <span className="dot" />
      {STATUS[status]}
    </span>
  )
}
