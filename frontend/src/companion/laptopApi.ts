import { ApiError } from '../api'
import type { CompanionInbox, PairingCode, StagedSubmission } from './types'

/**
 * The laptop-only companion routes (/api/companion/*). The server answers
 * these only for requests from this computer, so they live apart from the
 * phone's token-carrying client in ../mobile/client.ts.
 */
async function call<T>(path: string, method = 'GET'): Promise<T> {
  const response = await fetch(path, { method })
  const contentType = response.headers.get('content-type') ?? ''
  const body = contentType.includes('application/json') ? await response.json() : null
  if (!response.ok) throw new ApiError(body?.error ?? response.statusText, response.status)
  return body as T
}

export const companionApi = {
  inbox: () => call<CompanionInbox>('/api/companion'),
  newCode: () => call<PairingCode>('/api/companion/pairing', 'POST'),
  stage: (id: string) =>
    call<StagedSubmission>(`/api/companion/submissions/${encodeURIComponent(id)}/stage`, 'POST'),
  drop: (id: string) =>
    call<{ deleted: string }>(`/api/companion/submissions/${encodeURIComponent(id)}`, 'DELETE'),
  revoke: (deviceId: string) =>
    call<{ revoked: string }>(`/api/companion/devices/${encodeURIComponent(deviceId)}`, 'DELETE'),
}
