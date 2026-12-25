import { ProverError } from './prover-error'
import type { ProgramName, WorkerRequest, WorkerResponse } from './types'

interface Replies {
  'load-program': 'program-loaded'
  prove: 'prove-done'
  verify: 'verify-done'
}

type Reply<T extends keyof Replies> = Extract<WorkerResponse, { type: Replies[T] }>

export class WorkerClient {
  // Programs this worker holds.
  readonly loaded = new Set<ProgramName>()
  private worker: Worker
  // patches/0010: a rayon pool worker that traps leaves worker.js blocked in
  // the prove call, so its error arrives on this channel instead.
  private pool = new BroadcastChannel('wasm_bindgen_rayon')
  // The load, proof or check in flight; the page starts one at a time.
  private job: {
    program: ProgramName
    resolve: (reply: WorkerResponse) => void
    reject: (error: ProverError) => void
  } | null = null
  // The timings download can overlap a job.
  private download: { resolve: (trace: string) => void; reject: (error: ProverError) => void } | null = null
  private onMessage: (msg: WorkerResponse) => void

  constructor(onMessage: (msg: WorkerResponse) => void) {
    this.onMessage = onMessage
    // Use string URL to avoid Vite's worker import analysis — worker.js
    // lives in public/ and imports from /pkg/ which only exists at runtime.
    const workerUrl = new URL('/worker.js', window.location.origin)
    // Pool workers inherit this name; the channel is origin-wide.
    const name = crypto.randomUUID()
    this.worker = new Worker(workerUrl, { type: 'module', name })
    this.worker.onmessage = (e: MessageEvent<WorkerResponse>) => { this.receive(e.data) }
    this.worker.onerror = (e) => {
      console.error(e)
      this.receive({
        type: 'error',
        error: e.message || 'Failed to load WASM module. Run: wasm-pack build --release --target web',
      })
    }
    this.pool.onmessage = (e: MessageEvent<{ name: string; error: string }>) => {
      if (e.data.name !== name) return
      // Every pool worker traps on the same failure; the first report kills the session.
      this.pool.close()
      this.receive({ type: 'error', error: e.data.error, trapped: this.job?.program ?? true })
    }
  }

  send(msg: WorkerRequest, transfer?: Transferable[]) {
    this.worker.postMessage(msg, transfer ?? [])
  }

  run<T extends keyof Replies>(
    msg: Extract<WorkerRequest, { type: keyof Replies }> & { type: T },
    transfer?: Transferable[],
  ): Promise<Reply<T>> {
    return new Promise((resolve, reject) => {
      this.job = {
        program: msg.data.program,
        resolve: (reply) => { resolve(reply as Reply<T>) },
        reject,
      }
      this.send(msg, transfer)
    })
  }

  trace(): Promise<string> {
    return new Promise((resolve, reject) => {
      this.download = { resolve, reject }
      this.send({ type: 'get-trace' })
    })
  }

  terminate() {
    this.worker.terminate()
    this.pool.close()
  }

  private receive(msg: WorkerResponse) {
    const { job, download } = this
    if (job && (msg.type === 'program-loaded' || msg.type === 'prove-done' || msg.type === 'verify-done')) {
      this.job = null
      job.resolve(msg)
    } else if (msg.type === 'trace') {
      download?.resolve(msg.trace)
    } else if (msg.type === 'error' && msg.request === 'get-trace' && !msg.trapped) {
      download?.reject(new ProverError(msg))
    } else if (job && msg.type === 'error' && msg.request !== 'get-trace') {
      this.job = null
      job.reject(new ProverError(msg))
    } else {
      this.onMessage(msg)
    }
  }
}
