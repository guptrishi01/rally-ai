import { partKey } from '../partKey'

/** Orders "part2" before "part10", the way the server's natural sort does. */
function compareNatural(a: string, b: string): number {
  return partKey(a).localeCompare(partKey(b), undefined, { numeric: true })
}

export interface PairedPart {
  index: number
  exportName: string
  videos: string[]
}

/**
 * Computes the same pairing the server will, so it can be shown before
 * anything is uploaded.
 *
 * One export is the whole match, so every clip belongs to it and the names
 * don't have to agree. Two or more means an interrupted recording, and then
 * the filename is doing real work: it sets play order and says which clip
 * goes with which export.
 */
export function pairByName(
  exports: string[],
  videos: string[],
): { parts: PairedPart[]; unpaired: string[] } {
  const ordered = [...exports].sort(compareNatural)
  if (ordered.length < 2) {
    return {
      parts: ordered.map((exportName, i) => ({ index: i + 1, exportName, videos: [...videos] })),
      unpaired: [],
    }
  }

  const claimed = new Set<string>()
  const parts = ordered.map((exportName, i) => {
    const key = partKey(exportName)
    const matched = videos.filter((v) => partKey(v) === key)
    matched.forEach((v) => claimed.add(v))
    return { index: i + 1, exportName, videos: matched }
  })
  return { parts, unpaired: videos.filter((v) => !claimed.has(v)) }
}
