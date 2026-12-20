/**
 * The token an uploaded filename is paired on - the same rule, step for
 * step, as the server's `webapp/uploads.part_key`, so the preview shown
 * before upload is the pairing the server will make. Both sides are tested
 * against one list of cases (tests/webapp/part_key_cases.json).
 *
 * 1. What werkzeug's secure_filename keeps, except that letters and digits
 *    of every script are kept (the key never names a file on disk, and
 *    dropping them made "セット一.xlsx" and "セット二.xlsx" both "xlsx"):
 *    accents folded (NFKD, marks dropped), path separators and whitespace
 *    runs become "_", anything but letters, digits, "_", "." and "-" is
 *    dropped, then leading/trailing "." and "_" go.
 * 2. The stem (the last extension dropped), lowercased.
 * 3. Every run of anything but a letter or digit becomes one "_", trimmed -
 *    so "Set 2", "set-2" and "set.2" all pair.
 */
export function partKey(filename: string): string {
  const folded = filename.normalize('NFKD').replace(/\p{M}/gu, '')
  const secure = folded
    .replace(/[/\\]/g, ' ')
    .split(/\s+/)
    .filter((piece) => piece.length > 0)
    .join('_')
    .replace(/[^\p{L}\p{N}_.-]/gu, '')
    .replace(/^[._]+|[._]+$/g, '')
  const dot = secure.lastIndexOf('.')
  const stem = dot > 0 ? secure.slice(0, dot) : secure
  return stem
    .toLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu, '_')
    .replace(/^_+|_+$/g, '')
}
