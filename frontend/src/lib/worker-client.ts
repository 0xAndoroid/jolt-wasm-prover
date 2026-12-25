import { ProverError } from './prover-error'
import type { ProgramName, WorkerRequest, WorkerResponse } from './types'

interface Replies {
  'load-program': 'program-loaded'
  prove: 'prove-done'
  verify: 'verify-done'
}

type Reply<T extends keyof Replies> = Extract<WorkerResponse, { type: Replies[T] }>

type ClientState = 'starting' | 'ready' | 'switching' | 'dead'

const REPLY_TYPE: { [K in keyof Replies]: Replies[K] } = {
  'load-program': 'program-loaded',
  prove: 'prove-done',
  verify: 'verify-done',
}

export class WorkerClient {
  // Programs this worker holds.
  readonly loaded = new Set<ProgramName>()
  private worker: Worker
  // patches/0010: a rayon pool worker that traps leaves worker.js blocked in
  // the prove call, so its error arrives on this channel instead.
  private pool = new BroadcastChannel('wasm_bindgen_rayon')
  // Synchronous session and in-flight lifecycle; prevents overlapping requests
  // before React commits disabled state.
  private state: ClientState = 'starting'
  private busy = false
  // The load, proof or check in flight; the page starts one at a time.
  private job: {
    program: ProgramName
    expect: Replies[keyof Replies]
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

  private send(msg: WorkerRequest, transfer?: Transferable[]) {
    this.worker.postMessage(msg, transfer ?? [])
  }

  init(data: Extract<WorkerRequest, { type: 'init' }>['data']) {
    if (this.state !== 'starting') return
    this.send({ type: 'init', data })
  }

  setGpu(enabled: boolean): boolean {
    if (this.state !== 'ready' || this.busy) return false
    this.state = 'switching'
    this.send({ type: 'set-gpu', data: { enabled } })
    return true
  }

  // Serialises a full multi-step operation (downloads, input prep, worker call,
  // hashing) against other jobs and GPU switches.
  exclusive(fn: () => Promise<void>): Promise<void> | null {
    if (this.state !== 'ready' || this.busy) return null
    this.busy = true
    return fn().finally(() => {
      this.busy = false
    })
  }

  run<T extends keyof Replies>(
    msg: Extract<WorkerRequest, { type: keyof Replies }> & { type: T },
    transfer?: Transferable[],
  ): Promise<Reply<T>> {
    if (this.state === 'dead' || this.job) {
      return Promise.reject(
        new ProverError({ type: 'error', request: msg.type, error: 'A prover operation is already running.' }),
      )
    }
    return new Promise((resolve, reject) => {
      this.job = {
        program: msg.data.program,
        expect: REPLY_TYPE[msg.type],
        resolve: (reply) => { resolve(reply as Reply<T>) },
        reject,
      }
      this.send(msg, transfer)
    })
  }

  trace(): Promise<string> | null {
    if (this.state === 'starting' || this.state === 'dead' || this.download) return null
    return new Promise((resolve, reject) => {
      this.download = { resolve, reject }
      this.send({ type: 'get-trace' })
    })
  }

  // Marks the session dead without terminating worker.js (see useProver.die).
  markDead() {
    this.state = 'dead'
    this.busy = false
    this.job = null
    this.download = null
  }

  terminate() {
    this.markDead()
    this.worker.terminate()
    this.pool.close()
  }

  private receive(msg: WorkerResponse) {
    if (this.state === 'dead') return
    const { job, download } = this
    if (job && msg.type === job.expect) {
      this.job = null
      job.resolve(msg)
    } else if (msg.type === 'trace' && download) {
      this.download = null
      download.resolve(msg.trace)
    } else if (msg.type === 'error' && msg.request === 'get-trace' && !msg.trapped && download) {
      this.download = null
      download.reject(new ProverError(msg))
    } else if (job && msg.type === 'error' && msg.request !== 'get-trace') {
      this.job = null
      if (msg.trapped) this.markDead()
      job.reject(new ProverError(msg))
    } else {
      if (msg.type === 'init-done' && this.state === 'starting') this.state = 'ready'
      else if (msg.type === 'gpu-status' && this.state === 'switching') this.state = 'ready'
      else if (msg.type === 'error') this.markDead()
      this.onMessage(msg)
    }
  }
}
