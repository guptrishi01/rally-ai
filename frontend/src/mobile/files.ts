/**
 * Filenames, as the server will accept them.
 *
 * A file's upload slot *is* its filename on the laptop, and the server
 * refuses any slot name that werkzeug's secure_filename would change
 * (webapp/submissions.py safe_slot) - so the phone has to send the name
 * already in that form. secureFilename is a port of werkzeug's, including
 * its Windows rule, since the laptop runs Windows.
 */

import { partKey } from '../partKey.ts'

const WINDOWS_DEVICES = new Set([
  'CON', 'PRN', 'AUX', 'NUL',
  ...Array.from({ length: 9 }, (_, i) => `COM${i + 1}`),
  ...Array.from({ length: 9 }, (_, i) => `LPT${i + 1}`),
])

export function secureFilename(name: string): string {
  let cleaned = name
    .normalize('NFKD')
    .replace(/[\u0080-￿]/g, '')
    .replace(/[\\/]/g, ' ')
    .split(/\s+/)
    .filter(Boolean)
    .join('_')
    .replace(/[^A-Za-z0-9_.-]/g, '')
    .replace(/^[._]+|[._]+$/g, '')
  if (cleaned && WINDOWS_DEVICES.has(cleaned.split('.')[0].toUpperCase())) cleaned = `_${cleaned}`
  return cleaned
}

function extension(name: string): string {
  const dot = name.lastIndexOf('.')
  return dot > 0 ? name.slice(dot).toLowerCase().replace(/[^a-z0-9.]/g, '') : ''
}

/**
 * The laptop's natural sort (webapp/uploads._natural_key): numbers by value,
 * everything else by code point - not localeCompare, which orders scripts
 * the laptop does not.
 */
function compareNatural(a: string, b: string): number {
  const pa = a.split(/([0-9]+)/)
  const pb = b.split(/([0-9]+)/)
  for (let i = 0; i < Math.min(pa.length, pb.length); i += 1) {
    if (pa[i] === pb[i]) continue
    if (i % 2 === 1) return Number(pa[i]) - Number(pb[i]) || (pa[i] < pb[i] ? -1 : 1)
    return pa[i] < pb[i] ? -1 : 1
  }
  return pa.length - pb.length
}

/**
 * Picks a slot name for each file: its sanitized name, made unique, and
 * never one of the store's own reserved names.
 *
 * A name sanitizing would empty ("セット一.xlsx" keeps only "xlsx") becomes
 * "file-N" plus its extension, and N is shared by the files the laptop
 * would pair by name (partKey: "セット一.xlsx" and "セット一.MOV" are both
 * file-1) and counts up in the laptop's own sort of those names - so a
 * multi-part match named wholly in another script still pairs, in play
 * order. A name with no letter or digit to pair on gets a number of its own.
 *
 * @param files The files in the order picked.
 * @returns One slot name per file, same order.
 */
export function slotNames(files: { name: string }[]): string[] {
  const used = new Set<string>()
  const lost = files.map((file) => {
    const name = secureFilename(file.name)
    const ext = extension(file.name)
    const lower = name.toLowerCase()
    return !name || (ext.length > 1 && !lower.endsWith(ext))
  })
  // One group per pairing key among the renamed files; a key that is only
  // the extension ("🎾.mov" -> "mov") pairs nothing, so it is its own group
  // ("#<index>": a key never holds "#").
  const group = files.map((file, index) => {
    if (!lost[index]) return ''
    const key = partKey(file.name)
    return key && key !== extension(file.name).slice(1) ? key : `#${index}`
  })
  const groups = [...new Set(group.filter((_g, i) => lost[i]))].sort((a, b) =>
    a.startsWith('#') || b.startsWith('#')
      ? Number(a.startsWith('#')) - Number(b.startsWith('#')) ||
        Number(a.slice(1)) - Number(b.slice(1))
      : compareNatural(a, b),
  )
  return files.map((file, index) => {
    let name = secureFilename(file.name)
    const lower = name.toLowerCase()
    if (lost[index] || lower.startsWith('submission.json') || lower.endsWith('.tmp')) {
      const n = lost[index] ? groups.indexOf(group[index]) + 1 : index + 1
      name = `file-${n}${extension(file.name)}`
    }
    let candidate = name
    let n = 2
    while (used.has(candidate.toLowerCase())) {
      const dot = name.lastIndexOf('.')
      candidate = dot > 0 ? `${name.slice(0, dot)}-${n}${name.slice(dot)}` : `${name}-${n}`
      n += 1
    }
    used.add(candidate.toLowerCase())
    return candidate
  })
}

export function isExport(file: File): boolean {
  return file.name.toLowerCase().endsWith('.xlsx')
}

/** Random hex - crypto.randomUUID needs HTTPS, and the laptop serves plain HTTP. */
export function randomKey(): string {
  const bytes = new Uint8Array(16)
  crypto.getRandomValues(bytes)
  return Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('')
}
