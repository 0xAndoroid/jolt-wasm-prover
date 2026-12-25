import { Button } from './button'
import { AlertIcon } from './icons'
import type { Problem } from '@/lib/types'

// A dead prover is news for every program, so it replaces what one of them had to say.
export function Trouble({ ended, problem }: { ended: string | null; problem: Problem | null }) {
  const text = ended ?? problem?.text
  if (!text) return null
  return (
    <div className="trouble" data-ended={ended !== null || undefined}>
      <AlertIcon />
      <p>{text}</p>
      {ended !== null && (
        <Button className="reload" filled onPress={() => { location.reload() }}>Reload page</Button>
      )}
    </div>
  )
}
