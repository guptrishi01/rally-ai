import { createSHA256, type IHasher } from 'hash-wasm'

/**
 * SHA-256 on the phone, without crypto.subtle.
 *
 * The laptop serves the phone page over plain HTTP on the LAN, which is
 * not a secure context, so the browser's own crypto.subtle is missing.
 * hash-wasm (MIT, bundled - nothing is fetched at run time) provides a
 * WebAssembly SHA-256 that can be fed a file a chunk at a time and whose
 * internal state can be saved and restored: that is what lets a 10 GB
 * recording be hashed while it is read for upload, and the hash carry on
 * after the phone discards the page.
 */

export type { IHasher }

export async function newSha256(): Promise<IHasher> {
  const hasher = await createSHA256()
  hasher.init()
  return hasher
}

/** One-shot SHA-256 of a chunk, reusing one hasher (allocating WASM memory per chunk is slow). */
export async function chunkSha256(hasher: IHasher, bytes: Uint8Array): Promise<string> {
  hasher.init()
  hasher.update(bytes)
  return hasher.digest('hex')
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
