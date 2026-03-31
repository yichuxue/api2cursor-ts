/**
 * Route: POST /v1/messages
 *
 * Anthropic Messages API passthrough. Forwards requests directly to the
 * upstream Anthropic-compatible endpoint and handles the non-standard
 * `reasoning_content` field by injecting it as a proper thinking block.
 *
 * Non-streaming: calls _injectThinking() to rewrite the response.
 * Streaming: _processStream() buffers reasoning_content from delta events,
 * then when a text_delta arrives, emits synthetic thinking block events
 * (start/delta/stop) before the text content.
 */

import type { TurnContext } from '../utils/request-logger';
import {
  buildRouteContext,
  buildAnthropicTarget,
  injectInstructionsAnthropic,
  applyBodyModifications,
  applyHeaderModifications,
  sseEventMessage,
  chatErrorChunk,
} from './common';
import {
  forwardRequest,
  sseResponse,
  iterAnthropicSse,
  sseDataMessage,
  genId,
  errorJson,
} from '../utils/http';
import { thinkingCache } from '../utils/thinking-cache';
import { usageTracker } from '../utils/usage-tracker';
import {
  startTurn,
  attachUpstreamRequest,
  attachUpstreamResponse,
  attachClientResponse,
  appendUpstreamEvent,
  appendClientEvent,
  setStreamSummary,
  attachError,
  finalizeTurn,
} from '../utils/request-logger';
import { getDebugMode } from '../settings';

// ─── Main Handler ──────────────────────────────────────

export async function handleMessages(req: Request): Promise<Response> {
  const originalPayload = await req.json();
  const payload: any = JSON.parse(JSON.stringify(originalPayload));
  const model: string = payload.model || 'unknown';
  const isStream: boolean = payload.stream || false;

  console.log(`[透传] model=${model} 流式=${isStream}`);

  // Resolve model mapping and build context
  const mapping = buildRouteContext(model, isStream);
  const [url, headers] = buildAnthropicTarget(mapping);
  applyHeaderModifications(headers, mapping.headerModifications);

  // Start request logger turn
  const turn: TurnContext | null = startTurn({
    route: 'messages',
    clientModel: model,
    backend: 'anthropic',
    stream: isStream,
    clientRequest: originalPayload,
    requestHeaders: Object.fromEntries(req.headers.entries()),
    targetUrl: mapping.targetUrl,
    upstreamModel: model,
  });

  // Inject custom instructions into system field
  injectInstructionsAnthropic(payload, mapping.customInstructions, mapping.instructionsPosition);
  applyBodyModifications(payload, mapping.bodyModifications);

  // ─── Non-streaming path ──────────────────────────────
  if (!isStream) {
    attachUpstreamRequest(turn, payload, Object.fromEntries(headers.entries()));

    const [data, err] = await forwardRequest(url, headers, payload);
    if (err) {
      attachError(turn, { stage: 'forward_request', message: 'upstream request failed' });
      finalizeTurn(turn);
      return err;
    }

    attachUpstreamResponse(turn, data);
    _injectThinking(data);
    attachClientResponse(turn, data);

    // Track usage
    if (data?.usage) {
      usageTracker.record(model, data.usage, 'input_tokens', 'output_tokens');
    }

    finalizeTurn(turn);
    return new Response(JSON.stringify(data), {
      headers: { 'Content-Type': 'application/json' },
    });
  }

  // ─── Streaming path ──────────────────────────────────
  return sseResponse(async function* () {
    attachUpstreamRequest(turn, payload, Object.fromEntries(headers.entries()));

    try {
      // Forward as streaming request
      const [streamBody, err] = await forwardRequest(url, headers, payload, true);
      if (err || !streamBody) {
        const errMsg = err ? 'upstream returned error' : 'no stream body';
        attachError(turn, { stage: 'upstream_status', message: errMsg });
        setStreamSummary(turn, { status: 'error' });
        finalizeTurn(turn);
        yield chatErrorChunk(errMsg);
        return;
      }

      const summary = { upstream_event_count: 0, client_event_count: 0 };
      const clientEvents: string[] = [];

      for await (const out of _processStream(streamBody, turn, summary)) {
        clientEvents.push(out);
        yield out;
      }

      setStreamSummary(turn, summary);
      attachClientResponse(turn, {
        type: 'messages.stream.summary',
        event_count: clientEvents.length,
      });
      finalizeTurn(turn);
    } catch (e: any) {
      console.error(`请求上游失败: ${e}`);
      attachError(turn, { stage: 'request_exception', message: String(e) });
      setStreamSummary(turn, { status: 'error' });
      finalizeTurn(turn);
      yield sseDataMessage(JSON.stringify({ error: { message: String(e), type: 'proxy_error' } }));
    }
  });
}

// ─── Internal Helpers ──────────────────────────────────

/**
 * Inject non-standard `reasoning_content` as an Anthropic thinking block.
 * Mutates `data` in place.
 */
function _injectThinking(data: any): void {
  const rc =
    data.reasoning_content ||
    data.reasoningContent ||
    null;
  delete data.reasoning_content;
  delete data.reasoningContent;

  if (!rc) return;

  let content = data.content;
  if (!Array.isArray(content)) {
    content = [];
  }

  // Avoid duplicate injection
  if (content.some((b: any) => typeof b === 'object' && b !== null && b.type === 'thinking')) {
    return;
  }

  content.unshift({ type: 'thinking', thinking: rc });
  data.content = content;
  console.log(`已注入 thinking block (${rc.length} 字符)`);
}

/**
 * Process a streaming Anthropic Messages response.
 *
 * Buffers `reasoning_content` from delta events, then when a `text_delta`
 * arrives, emits synthetic thinking block events (start/delta/stop) before
 * the text content.
 *
 * Tracks content block indices and offsets them when injecting synthetic
 * thinking blocks to avoid index conflicts.
 */
async function* _processStream(
  body: ReadableStream<Uint8Array>,
  turn: TurnContext | null,
  summary: Record<string, number>,
): AsyncGenerator<string> {
  let reasoningBuf = '';
  let injected = false;
  let indexOffset = 0;

  for await (const [eventType, rawData] of iterAnthropicSse(body)) {
    appendUpstreamEvent(turn, { raw: `event: ${eventType}\ndata: ${JSON.stringify(rawData)}` });
    summary.upstream_event_count++;

    const eventData = rawData;
    let modified = false;

    // Extract reasoning_content from message or delta containers
    for (const containerKey of ['message', 'delta'] as const) {
      const container = eventData[containerKey];
      if (!container) continue;

      const rc = container.reasoning_content || container.reasoningContent || null;
      delete container.reasoning_content;
      delete container.reasoningContent;

      if (rc) {
        reasoningBuf += rc;
        modified = true;
      }
    }

    // When reasoning is buffered and first text_delta arrives, inject thinking blocks
    if (reasoningBuf && !injected) {
      if (eventData.delta?.type === 'text_delta') {
        injected = true;
        for (const injectedEvent of _emitThinkingBlocks(reasoningBuf)) {
          appendClientEvent(turn, { raw: injectedEvent });
          summary.client_event_count++;
          yield injectedEvent;
        }
        indexOffset = 1;
        reasoningBuf = '';
      }
    }

    // Offset content block indices when thinking blocks were injected
    if (indexOffset && 'index' in eventData) {
      eventData.index += indexOffset;
      modified = true;
    }

    const output = modified
      ? `event: ${eventType}\ndata: ${JSON.stringify(eventData)}\n\n`
      : `event: ${eventType}\ndata: ${JSON.stringify(rawData)}\n\n`;

    appendClientEvent(turn, { raw: output });
    summary.client_event_count++;
    yield output;
  }
}

/**
 * Generate a sequence of Anthropic thinking block SSE events.
 *
 * Emits content_block_start, content_block_delta (with thinking_delta),
 * and content_block_stop at index 0.
 */
function* _emitThinkingBlocks(text: string): Generator<string> {
  yield sseEventMessage(
    'content_block_start',
    {
      type: 'content_block_start',
      index: 0,
      content_block: { type: 'thinking', thinking: '' },
    },
  );

  yield sseEventMessage(
    'content_block_delta',
    {
      type: 'content_block_delta',
      index: 0,
      delta: { type: 'thinking_delta', thinking: text },
    },
  );

  yield sseEventMessage(
    'content_block_stop',
    {
      type: 'content_block_stop',
      index: 0,
    },
  );
}
