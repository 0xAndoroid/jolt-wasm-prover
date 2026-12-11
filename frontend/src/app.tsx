import { useRef } from 'react'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { StatusBadge } from '@/components/status-badge'
import { ModeSelector } from '@/components/mode-selector'
import { Sha2Inputs } from '@/components/sha2-inputs'
import { EcdsaInputs } from '@/components/ecdsa-inputs'
import { KeccakInputs } from '@/components/keccak-inputs'
import { ProgramPanel } from '@/components/program-panel'
import { useProver } from '@/hooks/use-prover'

export function App() {
  const {
    status,
    statusText,
    traceError,
    wasmReady,
    programStates,
    outputLogs,
    gpu,
    mode,
    modeReason,
    setMode,
    proveSha2,
    proveEcdsa,
    proveKeccak,
    verify,
    downloadTrace,
  } = useProver()

  const sha2MessageRef = useRef('Hello, world!')
  const keccakMessageRef = useRef('Hello, world!')
  const keccakItersRef = useRef(3)

  return (
    <div className="flex min-h-screen flex-col">
      <header className="border-b border-border bg-card">
        <div className="mx-auto flex max-w-4xl flex-wrap items-center gap-3 px-4 py-3">
          <img src="/favicon.png" alt="Jolt" className="h-6 w-6" />
          <span className="text-sm font-semibold font-mono tracking-tight">
            Jolt WASM Prover
          </span>
          <StatusBadge status={status} className="ml-auto sm:order-last sm:ml-0" />
          <ModeSelector
            mode={mode}
            gpuAvailable={gpu !== null && (gpu.status === 'ok' || gpu.status === 'disabled')}
            reason={modeReason}
            disabled={!wasmReady || status === 'proving' || status === 'loading'}
            onChange={setMode}
            className="basis-full sm:ml-auto sm:basis-auto"
          />
        </div>
      </header>

      <main className="mx-auto w-full max-w-4xl flex-1 px-4 py-8 md:py-12">
        <div className="mb-8">
          <h1 className="text-2xl font-bold font-mono md:text-3xl">
            Zero-Knowledge Prover
          </h1>
          <p className="mt-2 text-sm text-muted-foreground">
            Generate and verify ZK proofs in-browser using Jolt zkVM compiled to
            WebAssembly.
          </p>
        </div>

        {(status === 'error' || traceError) && (
          <div className="mb-6 rounded-md border border-destructive/30 bg-destructive/10 px-4 py-3 text-sm text-destructive">
            {status === 'error' && <div>{statusText}</div>}
            {traceError && <div>{traceError}</div>}
          </div>
        )}

        <Tabs defaultValue="sha2">
          <TabsList variant="folder">
            <TabsTrigger value="sha2">SHA-256</TabsTrigger>
            <TabsTrigger value="keccak">Keccak Chain</TabsTrigger>
            <TabsTrigger value="ecdsa">ECDSA</TabsTrigger>
          </TabsList>

          <TabsContent value="sha2" id="page-sha2">
            <ProgramPanel
              programState={programStates.sha2}
              appStatus={status}
              wasmReady={wasmReady}
              output={outputLogs.sha2}
              onProve={() => { void proveSha2(sha2MessageRef.current) }}
              onVerify={() => { verify('sha2') }}
              onTrace={downloadTrace}
            >
              <Sha2Inputs
                onMessageChange={(msg) => {
                  sha2MessageRef.current = msg
                }}
              />
            </ProgramPanel>
          </TabsContent>

          <TabsContent value="keccak" id="page-keccak">
            <ProgramPanel
              programState={programStates.keccak}
              appStatus={status}
              wasmReady={wasmReady}
              output={outputLogs.keccak}
              onProve={() => {
                void proveKeccak(keccakMessageRef.current, keccakItersRef.current)
              }}
              onVerify={() => { verify('keccak') }}
              onTrace={downloadTrace}
            >
              <KeccakInputs
                onInputsChange={(msg, iters) => {
                  keccakMessageRef.current = msg
                  keccakItersRef.current = iters
                }}
              />
            </ProgramPanel>
          </TabsContent>

          <TabsContent value="ecdsa" id="page-ecdsa">
            <ProgramPanel
              programState={programStates.ecdsa}
              appStatus={status}
              wasmReady={wasmReady}
              output={outputLogs.ecdsa}
              onProve={() => { void proveEcdsa() }}
              onVerify={() => { verify('ecdsa') }}
              onTrace={downloadTrace}
            >
              <EcdsaInputs />
            </ProgramPanel>
          </TabsContent>
        </Tabs>
      </main>
    </div>
  )
}
