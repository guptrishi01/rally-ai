/**
 * The token an uploaded filename is paired on - the same rule, step for
 * step, as the server's `webapp/uploads.part_key`, so the preview shown
 * before upload is the pairing the server will make. Both sides are tested
 * against one list of cases (tests/webapp/part_key_cases.json).
 *
 * 1. What werkzeug's secure_filename keeps: ASCII only, path separators and
 *    whitespace runs become "_", anything but letters, digits, "_", "." and
 *    "-" is dropped, then leading/trailing "." and "_" go.
 * 2. The stem (the last extension dropped), lowercased.
 * 3. Every run of anything but a letter or digit becomes one "_", trimmed -
 *    so "Set 2", "set-2" and "set.2" all pair.
 */
export function partKey(filename: string): string {
  const ascii = filename.normalize('NFKD').replace(/[^\x00-\x7f]/g, '')
  const secure = ascii
    .replace(/[/\\]/g, ' ')
    .split(/\s+/)
    .filter((piece) => piece.length > 0)
    .join('_')
    .replace(/[^A-Za-z0-9_.-]/g, '')
    .replace(/^[._]+|[._]+$/g, '')
  const dot = secure.lastIndexOf('.')
  const stem = dot > 0 ? secure.slice(0, dot) : secure
  return stem
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '_')
    .replace(/^_+|_+$/g, '')
}
