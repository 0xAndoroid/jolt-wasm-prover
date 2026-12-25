import type { ErrorReply } from './types'

// An error reply of the worker.
export class ProverError extends Error {
  readonly reply: ErrorReply

  constructor(reply: ErrorReply) {
    super(reply.error)
    this.reply = reply
  }
}
