export const controllerUnavailable = 'Could not reach the local controller. Start it or wait for it to reconnect, then retry.';

export type FailedRequest = { error?: unknown; response?: Response };

export function errorMessage(error: unknown, fallback: string) {
  return error && typeof error === 'object' && 'message' in error && typeof error.message === 'string'
    ? error.message
    : fallback;
}

/**
 * Whether there's no complete response. The connection can drop after a successful response starts.
 * A SyntaxError means all of it arrived, but it isn't valid JSON.
 */
export function connectionLost({ error, response }: FailedRequest) {
  return !response || (response.ok && !(error instanceof SyntaxError));
}

/** The controller's error code. Browser errors can also have a code, but it's a number. */
export function errorCode({ error }: FailedRequest) {
  return error && typeof error === 'object' && 'code' in error && typeof error.code === 'string' ? error.code : null;
}

export function requestError(result: FailedRequest, fallback: string) {
  if (connectionLost(result)) return controllerUnavailable;
  return errorCode(result) === null ? fallback : errorMessage(result.error, fallback);
}
