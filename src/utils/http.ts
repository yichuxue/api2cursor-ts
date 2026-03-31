/**
 * HTTP Utilities — header builders, upstream forwarding, SSE stream parsing, response construction.
 *
 * Ported from utils/http.py for the Bun runtime.
 */

// ─── ID Generation ─────────────────────────────────────

export function genId(prefix: string = ''): string {
  return `${prefix}${crypto.randomUUID().replace(/-/g, '').slice(0, 24)}`;
}

// ─── Header Builders ───────────────────────────────────

export function buildOpenaiHeaders(key: string): Headers {
  return new Headers({
    Authorization: `Bearer ${key}`,
    'Content-Type': 'application/json',
  });
}

export function buildAnthropicHeaders(key: string): Headers {
  const headers = new Headers({
    'anthropic-version': '2023-06-01',
    'Content-Type': 'application/json',
  });
  if (key.startsWith('sk-')) {
    headers.set('x-api-key', key);
  } else {
    headers.set('Authorization', `Bearer ${key}`);
  }
  return headers;
}

export function buildGeminiHeaders(key: string): Headers {
  const headers = new Headers({
    'Content-Type': 'application/json',
  });
  if (key.startsWith('AIza')) {
    headers.set('x-goog-api-key', key);
  } else {
    headers.set('Authorization', `Bearer ${key}`);
  }
  return headers;
}

// ─── Response Helpers ──────────────────────────────────

export function sseDataMessage(data: string): string {
  return `data: ${data}\n\n`;
}

export function sseEventMessage(event: string, data: string): string {
  return `event: ${event}\ndata: ${data}\n\n`;
}

export function errorJson(
  message: string,
  errorType: string = 'proxy_error',
  status: number = 502,
): Response {
  return new Response(
    JSON.stringify({
      error: { message: String(message), type: errorType },
    }),
    {
      status,
      headers: { 'Content-Type': 'application/json' },
    },
  );
}

export function sseResponse(
  generator: () => AsyncGenerator<string>,
): Response {
  const encoder = new TextEncoder();

  const body = new ReadableStream({
    async start(controller) {
      try {
        for await (const chunk of generator()) {
          controller.enqueue(encoder.encode(chunk));
        }
      } finally {
        controller.close();
      }
    },
  });

  return new Response(body, {
    headers: {
      'Content-Type': 'text/event-stream',
      'Cache-Control': 'no-cache',
      'X-Accel-Buffering': 'no',
    },
  });
}

// ─── Upstream Request Forwarding ───────────────────────

export async function forwardRequest(
  url: string,
  headers: Headers,
  payload: any,
  stream: boolean = false,
): Promise<[any, Response | null]> {
  try {
    const response = await fetch(url, {
      method: 'POST',
      headers,
      body: JSON.stringify(payload),
    });

    if (!response.ok) {
      const bodyText = await response.text();
      console.warn(`Upstream returned ${response.status}: ${bodyText.slice(0, 300)}`);

      if (stream) {
        const errorResp = new Response(bodyText, {
          status: response.status,
          headers: {
            'Content-Type':
              response.headers.get('Content-Type') ?? 'application/json',
          },
        });
        return [null, errorResp];
      }
      const errorResp = new Response(bodyText, {
        status: response.status,
        headers: {
          'Content-Type':
            response.headers.get('Content-Type') ?? 'application/json',
        },
      });
      return [null, errorResp];
    }

    if (stream) {
      // For streaming, return the body ReadableStream directly.
      return [response.body, null];
    }

    // Non-streaming: parse the full JSON response.
    const json = await response.json();
    return [json, null];
  } catch (e: any) {
    console.error(`Upstream request failed: ${e}`);
    if (stream) {
      return [null, errorJson(String(e))];
    }
    return [null, errorJson(String(e))];
  }
}

// ─── SSE Stream Parsing ────────────────────────────────

/**
 * Iterate over complete lines from a ReadableStream<Uint8Array>.
 *
 * This is the core buffering primitive. TCP chunks do not respect line
 * boundaries, so we must buffer partial lines across reads and only yield
 * once a full line (terminated by \n) has been accumulated.
 */
async function* iterLines(
  body: ReadableStream<Uint8Array>,
): AsyncGenerator<string> {
  const reader = body.getReader();
  const decoder = new TextDecoder();

  let buffer = '';

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });

      // Split on \n — this handles both \n and \r\n because we strip \r
      // from every yielded line.
      let newlineIdx: number;
      while ((newlineIdx = buffer.indexOf('\n')) !== -1) {
        const line = buffer.slice(0, newlineIdx).replace(/\r/g, '');
        buffer = buffer.slice(newlineIdx + 1);
        yield line;
      }
    }

    // Flush any remaining content that didn't end with a newline.
    if (buffer.length > 0) {
      yield buffer.replace(/\r/g, '');
    }
  } finally {
    reader.releaseLock();
  }
}

/**
 * Parse an OpenAI-style SSE stream.
 *
 * Yields parsed JSON objects from `data: {...}` lines.
 * Yields `null` when `data: [DONE]` is encountered.
 */
export async function* iterOpenaiSse(
  body: ReadableStream<Uint8Array>,
): AsyncGenerator<any | null> {
  for await (const line of iterLines(body)) {
    if (!line) continue;
    if (!line.startsWith('data:')) continue;

    const dataStr = line.slice(5).trim();
    if (dataStr === '[DONE]') {
      yield null;
      return;
    }
    try {
      yield JSON.parse(dataStr);
    } catch {
      continue;
    }
  }
}

/**
 * Internal: parse a generic SSE stream with `event:` and `data:` fields.
 *
 * Per the SSE specification, an empty line is the event boundary.
 * We reset `eventType` at each boundary so that a prior event's type
 * does not leak into the next event.
 */
async function* iterEventSse(
  body: ReadableStream<Uint8Array>,
): AsyncGenerator<[string, any]> {
  let eventType = '';

  for await (const line of iterLines(body)) {
    if (!line) {
      // Empty line = event boundary.
      eventType = '';
      continue;
    }

    if (line.startsWith('event:')) {
      eventType = line.slice(6).trim();
    } else if (line.startsWith('data:')) {
      const dataStr = line.slice(5).trim();
      if (!dataStr) continue;
      try {
        yield [eventType, JSON.parse(dataStr)];
      } catch {
        continue;
      }
    }
  }
}

/**
 * Parse an Anthropic SSE stream.
 *
 * Yields `[eventType, dataDict]` tuples.
 */
export async function* iterAnthropicSse(
  body: ReadableStream<Uint8Array>,
): AsyncGenerator<[string, any]> {
  yield* iterEventSse(body);
}

/**
 * Parse an OpenAI Responses SSE stream.
 *
 * Yields `[eventType, dataDict]` tuples.
 */
export async function* iterResponsesSse(
  body: ReadableStream<Uint8Array>,
): AsyncGenerator<[string, any]> {
  yield* iterEventSse(body);
}

/**
 * Parse a Gemini SSE stream.
 *
 * Each `data:` line is a complete `GenerateContentResponse` JSON object.
 * Yields parsed JSON dicts.
 */
export async function* iterGeminiSse(
  body: ReadableStream<Uint8Array>,
): AsyncGenerator<any> {
  for await (const line of iterLines(body)) {
    if (!line) continue;
    if (!line.startsWith('data:')) continue;

    const dataStr = line.slice(5).trim();
    if (!dataStr) continue;
    try {
      yield JSON.parse(dataStr);
    } catch {
      continue;
    }
  }
}
