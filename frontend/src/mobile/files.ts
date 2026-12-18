/**
 * Filenames, as the server will accept them.
 *
 * A file's upload slot *is* its filename on the laptop, and the server
 * refuses any slot name that werkzeug's secure_filename would change
 * (webapp/submissions.py safe_slot) - so the phone has to send the name
 * already in that form. secureFilename is a port of werkzeug's, including
 * its Windows rule, since the laptop runs Windows.
 */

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
 * Picks a slot name for each file: its sanitized name, made unique, and
 * never one of the store's own reserved names.
 *
 * @param files The files in the order picked.
 * @returns One slot name per file, same order.
 */
export function slotNames(files: File[]): string[] {
  const used = new Set<string>()
  return files.map((file, index) => {
    let name = secureFilename(file.name)
    const lower = name.toLowerCase()
    const ext = extension(file.name)
    // A stem made only of characters sanitizing drops ("練習.mov") would
    // leave "mov": no extension, so the laptop would take an export for a
    // video and not see a video as one. Such a file gets a plain name.
    const lostExtension = ext.length > 1 && !lower.endsWith(ext)
    if (!name || lostExtension || lower.startsWith('submission.json') || lower.endsWith('.tmp')) {
      name = `file-${index + 1}${extension(file.name)}`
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
