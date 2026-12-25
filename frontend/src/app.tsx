import { AlertIcon } from '@/components/icons'
import { StatusBadge } from '@/components/status-badge'
import { Workspace } from '@/components/workspace'
import { useProver } from '@/hooks/use-prover'

export function App() {
  const prover = useProver()
  const supported = prover.session !== 'unsupported'

  return (
    <>
      <header>
        <img src="/favicon.png" alt="" width={28} height={28} decoding="sync" />
        <span>Jolt</span>
        {supported && <StatusBadge prover={prover} />}
      </header>
      <main>
        <h1>Prove a program in your browser</h1>
        <p className="lead">
          Pick a program, prove that it ran correctly, then check the proof. It all runs on this
          device, with the Jolt zkVM.
        </p>
        {supported ? (
          <Workspace prover={prover} />
        ) : (
          <div className="card unsupported">
            <AlertIcon />
            <h2>This browser cannot run the prover</h2>
            <p>Open jolt.rs in an up-to-date Chrome or Safari, in a normal tab.</p>
          </div>
        )}
      </main>
    </>
  )
}
