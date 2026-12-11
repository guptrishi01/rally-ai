import { createSHA256, type IHasher } from 'hash-wasm'

/**
 * SHA-256 on the phone, without crypto.subtle, and without freezing the page.
 *
 * The laptop serves the phone page over plain HTTP on the LAN, which is
 * not a secure context, so the browser's own crypto.subtle is missing.
 * hash-wasm (MIT, bundled - nothing is fetched at run time) provides a
 * WebAssembly SHA-256 that can be fed a file a chunk at a time and whose
 * internal state can be saved and restored: that is what lets a 10 GB
 * recording be hashed while it is read for upload, and the hash carry on
 * after the phone discards the page.
 *
 * Hashing an 8 MB chunk twice (once for the chunk's own checksum, once
 * into the whole-file hash) is real CPU work: done in one go on the page's
 * own thread it froze the phone page for most of a second per chunk
 * (measured 996 ms at the iPhone 13 viewport in Chromium on the laptop; an
 * iPhone's CPU is slower and was not measured). So the reading and hashing
 * happen off the page's thread:
 *
 * - normally in a Web Worker - this same module, started as a worker by
 *   the uploader (`new Worker(new URL('./hashing.ts', import.meta.url))`).
 *   The worker reads the file range, hashes it and hands back each piece
 *   to send as a Blob;
 * - if a worker cannot be started, on the page itself, but in 256 KB
 *   slices with a yield to the browser between each, so a tap or a
 *   progress update is never held up for long.
 *
 * Both run the same `readAndHash`, so they produce the same pieces, the
 * same checksums and the same saved hash state.
 *
 * Why the pieces come back as Blobs: handing `fetch()` an 8 MB Uint8Array
 * body still froze the page for about 400 ms per chunk after hashing moved
 * to the worker (measured in Chromium on the laptop), while a Blob body of
 * the same size cost about 11 ms. Each piece's Blob is built from exactly
 * the bytes its SHA-256 was computed over, after hashing them, and a Blob
 * cannot be changed once built - so the bytes sent are the bytes hashed by
 * construction. (A fresh `file.slice()` would be read again by the browser
 * at send time, and a file changed in between would only be caught by the
 * laptop's 422, not prevented.)
 */

export type { IHasher }

/** Bytes hashed between yields when hashing on the page's own thread. */
export const PAGE_SLICE_BYTES = 256 * 1024
/** How long a worker gets to answer its first message before the page hashes instead. */
const WORKER_START_MS = 5000

export async function newSha256(): Promise<IHasher> {
  const hasher = await createSHA256()
  hasher.init()
  return hasher
}

/** A hasher's saved state as text, for localStorage. */
export function encodeState(state: Uint8Array): string {
  let binary = ''
  for (let i = 0; i < state.length; i += 1) binary += String.fromCharCode(state[i])
  return btoa(binary)
}

export function decodeState(text: string): Uint8Array {
  const binary = atob(text)
  const out = new Uint8Array(binary.length)
  for (let i = 0; i < binary.length; i += 1) out[i] = binary.charCodeAt(i)
  return out
}

/** One read of a file range, hashed. */
export interface ReadResult {
  /** How many bytes were read (fewer than asked if the file could not be read in full). */
  length: number
  /**
   * Each requested piece's bytes, in the order asked, as an immutable Blob
   * built from the very bytes that were hashed into `pieceSha256` - the
   * body to send. Empty after a short read.
   */
  pieces: Blob[]
  /** SHA-256 (hex) of each requested piece, in the order asked. */
  pieceSha256: string[]
  /** The whole-file hasher's state after these bytes, for resuming later. */
  state: Uint8Array
}

/**
 * Reads a file front to back and keeps its running whole-file SHA-256.
 *
 * One instance hashes one file at a time: `start` begins (or resumes) a
 * file, each `read` must follow on from the previous one, `digest` ends it.
 */
export interface FileHashing {
  /** Where the page's work happens, for the record: "worker" or "page". */
  readonly where: 'worker' | 'page'
  /**
   * Begins a file's hash afresh, or carries on from a saved state.
   *
   * @throws Error when the saved state cannot be loaded (the caller starts over).
   */
  start(state: Uint8Array | null): Promise<void>
  /**
   * Reads bytes first..last (inclusive) of `file`, feeds them all into the
   * whole-file hash and hashes each of `pieces` (absolute, inclusive ranges
   * inside first..last) on its own.
   *
   * When fewer bytes come back than asked, nothing is fed into the
   * whole-file hash and no piece is hashed - the caller reports the short
   * read.
   */
  read(
    file: Blob,
    first: number,
    last: number,
    pieces: [number, number][],
  ): Promise<ReadResult>
  /** The whole-file SHA-256 (hex) of everything read since `start`. */
  digest(): Promise<string>
  /** Releases the worker, if any. */
  close(): void
}

/** Yields to the browser so input, timers and painting can run. */
function yieldToBrowser(): Promise<void> {
  return new Promise((resolve) => {
    if (typeof MessageChannel === 'undefined') {
      setTimeout(resolve, 0)
      return
    }
    const channel = new MessageChannel()
    channel.port1.onmessage = () => {
      channel.port1.close()
      resolve()
    }
    channel.port2.postMessage(null)
  })
}

/** Feeds `bytes` into `hasher`, `slice` bytes at a time with a yield between (0 = all at once). */
async function feed(hasher: IHasher, bytes: Uint8Array, slice: number): Promise<void> {
  if (slice <= 0 || bytes.length <= slice) {
    hasher.update(bytes)
    return
  }
  for (let at = 0; at < bytes.length; at += slice) {
    hasher.update(bytes.subarray(at, Math.min(bytes.length, at + slice)))
    await yieldToBrowser()
  }
}

/**
 * The read-and-hash step both the worker and the page fallback run.
 *
 * Args:
 *   file: The file to read.
 *   first: First byte to read.
 *   last: Last byte to read (inclusive).
 *   pieces: Absolute inclusive ranges inside first..last to hash on their own.
 *   fileHasher: The running whole-file hasher.
 *   chunkHasher: A hasher reused for each piece.
 *   slice: Bytes hashed between yields; 0 hashes each range in one go.
 *
 * Returns:
 *   How many bytes were read, each piece as a Blob with its SHA-256, and
 *   the whole-file hasher's state.
 */
export async function readAndHash(
  file: Blob,
  first: number,
  last: number,
  pieces: [number, number][],
  fileHasher: IHasher,
  chunkHasher: IHasher,
  slice: number,
): Promise<ReadResult> {
  const bytes = new Uint8Array(await file.slice(first, last + 1).arrayBuffer())
  if (bytes.length !== last - first + 1) {
    return { length: bytes.length, pieces: [], pieceSha256: [], state: fileHasher.save() }
  }
  const pieceSha256: string[] = []
  const pieceBlobs: Blob[] = []
  for (const [start, end] of pieces) {
    const piece = bytes.subarray(start - first, end - first + 1)
    chunkHasher.init()
    await feed(chunkHasher, piece, slice)
    pieceSha256.push(chunkHasher.digest('hex'))
    // The Blob constructor copies `piece` as it stands now - the bytes just
    // hashed, which nothing writes to (`bytes` never leaves this function) -
    // and a Blob is immutable, so what is sent is what was hashed.
    pieceBlobs.push(new Blob([piece], { type: 'application/octet-stream' }))
  }
  await feed(fileHasher, bytes, slice)
  return { length: bytes.length, pieces: pieceBlobs, pieceSha256, state: fileHasher.save() }
}

/** The page-thread FileHashing: the same work, sliced, with yields. */
export async function pageHashing(slice: number = PAGE_SLICE_BYTES): Promise<FileHashing> {
  const fileHasher = await newSha256()
  const chunkHasher = await newSha256()
  return {
    where: 'page',
    async start(state) {
      fileHasher.init()
      if (state) fileHasher.load(state)
    },
    read: (file, first, last, pieces) =>
      readAndHash(file, first, last, pieces, fileHasher, chunkHasher, slice),
    async digest() {
      return fileHasher.digest('hex')
    },
    close() {},
  }
}

/** A request to the hashing worker. */
type WorkerRequest =
  | { id: number; op: 'start'; state: Uint8Array | null }
  | { id: number; op: 'read'; file: Blob; first: number; last: number; pieces: [number, number][] }
  | { id: number; op: 'digest' }

/** A request before it is numbered (Omit, applied to each kind of request). */
type Unnumbered<T> = T extends unknown ? Omit<T, 'id'> : never

/** The hashing worker's answer to one request. */
type WorkerReply =
  | { id: number; ok: true; result?: ReadResult; hex?: string }
  | { id: number; ok: false; error: string }

/**
 * The FileHashing that runs in a Web Worker started from this module.
 *
 * Args:
 *   worker: The started worker.
 *
 * Returns:
 *   The worker-backed FileHashing, once the worker has answered a first
 *   message.
 *
 * Throws:
 *   Error: When the worker does not load or does not answer within
 *   WORKER_START_MS.
 */
export async function workerHashing(worker: Worker): Promise<FileHashing> {
  let nextId = 0
  let broken: string | null = null
  const waiting = new Map<number, { resolve: (r: WorkerReply) => void; reject: (e: Error) => void }>()

  const failAll = (reason: string) => {
    broken = reason
    for (const { reject } of waiting.values()) reject(new Error(reason))
    waiting.clear()
  }
  worker.onmessage = (event: MessageEvent<WorkerReply>) => {
    const entry = waiting.get(event.data.id)
    if (!entry) return
    waiting.delete(event.data.id)
    if (event.data.ok) entry.resolve(event.data)
    else entry.reject(new Error(event.data.error))
  }
  worker.onerror = (event) => {
    event.preventDefault()
    failAll(`The phone's hashing worker stopped: ${event.message || 'no reason given'}.`)
  }
  worker.onmessageerror = () => failAll("The phone's hashing worker sent something unreadable.")

  const ask = (request: Unnumbered<WorkerRequest>, transfer: Transferable[] = []) =>
    new Promise<WorkerReply>((resolve, reject) => {
      if (broken) {
        reject(new Error(broken))
        return
      }
      const id = (nextId += 1)
      waiting.set(id, { resolve, reject })
      worker.postMessage({ ...request, id }, transfer)
    })

  // The first answer proves the worker loaded (a module worker that fails
  // to load may say nothing at all, hence the timeout).
  let timer = 0
  try {
    await Promise.race([
      ask({ op: 'start', state: null }),
      new Promise<never>((_, reject) => {
        timer = window.setTimeout(
          () => reject(new Error('The hashing worker did not start.')),
          WORKER_START_MS,
        )
      }),
    ])
  } catch (error) {
    worker.terminate()
    throw error
  } finally {
    window.clearTimeout(timer)
  }

  return {
    where: 'worker',
    async start(state) {
      await ask({ op: 'start', state })
    },
    async read(file, first, last, pieces) {
      const reply = await ask({ op: 'read', file, first, last, pieces })
      if (!reply.ok || !reply.result) throw new Error('The hashing worker gave no result.')
      return reply.result
    },
    async digest() {
      const reply = await ask({ op: 'digest' })
      if (!reply.ok || typeof reply.hex !== 'string') {
        throw new Error('The hashing worker gave no digest.')
      }
      return reply.hex
    },
    close() {
      failAll('closed')
      worker.terminate()
    },
  }
}

/**
 * Starts hashing off the page's thread when it can, on it (sliced) when not.
 *
 * Args:
 *   makeWorker: Starts the hashing worker; may throw or return null where
 *     workers are unavailable.
 *
 * Returns:
 *   A FileHashing; check `where` to see which one it is.
 */
export async function openHashing(makeWorker: () => Worker | null): Promise<FileHashing> {
  let worker: Worker | null = null
  try {
    worker = typeof Worker === 'undefined' ? null : makeWorker()
  } catch {
    worker = null
  }
  if (worker) {
    try {
      return await workerHashing(worker)
    } catch {
      // Fall through to the page: slower to the touch, same result.
    }
  }
  return pageHashing()
}

/** The worker side: answers WorkerRequests with this module's own readAndHash. */
function serveAsWorker(scope: {
  onmessage: ((event: MessageEvent<WorkerRequest>) => void) | null
  postMessage: (message: WorkerReply, transfer: Transferable[]) => void
}): void {
  let hashers: Promise<[IHasher, IHasher]> | null = null
  const ready = () => (hashers ??= Promise.all([newSha256(), newSha256()]))
  // Requests are answered strictly in order: each read follows on from the last.
  let queue: Promise<void> = Promise.resolve()

  const handle = async (request: WorkerRequest): Promise<void> => {
    try {
      const [fileHasher, chunkHasher] = await ready()
      if (request.op === 'start') {
        fileHasher.init()
        if (request.state) fileHasher.load(request.state)
        scope.postMessage({ id: request.id, ok: true }, [])
      } else if (request.op === 'read') {
        const result = await readAndHash(
          request.file,
          request.first,
          request.last,
          request.pieces,
          fileHasher,
          chunkHasher,
          0,
        )
        // Blobs cross to the page as handles to the same immutable data, not copies.
        scope.postMessage({ id: request.id, ok: true, result }, [])
      } else {
        scope.postMessage({ id: request.id, ok: true, hex: fileHasher.digest('hex') }, [])
      }
    } catch (error) {
      scope.postMessage({ id: request.id, ok: false, error: String(error) }, [])
    }
  }
  scope.onmessage = (event) => {
    const request = event.data
    queue = queue.then(() => handle(request))
  }
}

// Started as a worker (no window, a message handler slot): serve requests.
if (typeof window === 'undefined' && typeof self !== 'undefined' && 'onmessage' in self) {
  serveAsWorker(self as unknown as Parameters<typeof serveAsWorker>[0])
}
