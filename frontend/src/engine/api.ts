// Client of the optional FastAPI backend. Without VITE_API_URL the site is fully static.
export const API_URL = ((import.meta.env.VITE_API_URL as string | undefined) ?? '').replace(/\/+$/, '')

export class ApiFailure extends Error {
  constructor(message: string, readonly status: number, readonly code: string, readonly retryAfter?: number) {
    super(message)
  }
  /** Network problems, cold starts and overload are worth retrying; a rejected request is not. */
  get transient() {
    return this.status === 0 || this.status === 429 || this.status >= 500
  }
}

export async function api<T>(path: string, init: RequestInit & { timeout?: number } = {}): Promise<T> {
  const { timeout = 12_000, ...rest } = init
  let response: Response
  try {
    response = await fetch(API_URL + path, {
      ...rest,
      signal: AbortSignal.timeout(timeout),
      headers: { ...(rest.body ? { 'Content-Type': 'application/json' } : {}), ...rest.headers },
    })
  } catch {
    throw new ApiFailure('The API did not answer.', 0, 'unreachable')
  }
  const body = await response.json().catch(() => null)
  if (!response.ok) {
    const retry = Number(response.headers.get('Retry-After'))
    throw new ApiFailure(body?.error?.message ?? `The API answered with HTTP ${response.status}.`, response.status, body?.error?.code ?? 'http_error', retry || undefined)
  }
  return body as T
}

export const backoff = (attempt: number, base = 1000, max = 30_000) => Math.min(base * 2 ** attempt, max)
export const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms))
