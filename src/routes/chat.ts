/**
 * 路由: /v1/chat/completions
 *
 * 处理 Cursor 发来的 OpenAI Chat Completions 格式请求。
 * 根据模型映射的后端类型，转发到不同上游接口。
 */

import { getDebugMode } from '../settings';
import {
  AnthropicStreamConverter,
  ccToMessagesRequest,
  messagesToCcResponse,
} from '../adapters/cc-anthropic-adapter';
import {
  GeminiStreamConverter,
  ccToGeminiRequest,
  geminiToCcResponse,
} from '../adapters/cc-gemini-adapter';
import { normalizeRequest, fixResponse, fixStreamChunk } from '../adapters/openai-compat-fixer';
import {
  ResponsesToCCStreamConverter,
  ccToResponsesRequest,
  responsesToCcResponse,
  responsesToCc,
} from '../adapters/responses-cc-adapter';
import {
  buildRouteContext,
  buildOpenaiTarget,
  buildResponsesTarget,
  buildAnthropicTarget,
  buildGeminiTarget,
  injectInstructionsCc,
  injectInstructionsResponses,
  injectInstructionsAnthropic,
  applyBodyModifications,
  applyHeaderModifications,
  chatErrorChunk,
  logRouteContext,
  logUsage,
} from './common';
import {
  forwardRequest,
  iterOpenaiSse,
  iterResponsesSse,
  iterGeminiSse,
  iterAnthropicSse,
  sseResponse,
  sseDataMessage,
  errorJson,
} from '../utils/http';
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
  type TurnContext,
} from '../utils/request-logger';
import { ThinkTagExtractor } from '../utils/think-tag';
import { thinkingCache } from '../utils/thinking-cache';
import { usageTracker } from '../utils/usage-tracker';
import type { RouteContext, JsonDict } from '../types';

function dbg(message: string): void {
  if (getDebugMode() === 'simple' || getDebugMode() === 'verbose') {
    console.log(`[chat] ${message}`);
  }
}

function extractResponsesUsage(eventData: any): JsonDict | null {
  if (typeof eventData !== 'object' || eventData === null) return null;
  if (typeof eventData.usage === 'object') return eventData.usage;
  const resp = eventData.response;
  if (typeof resp === 'object' && resp?.usage) return resp.usage;
  return null;
}

export async function handleChat(req: Request): Promise<Response> {
  const originalPayload = await req.json();
  const { payload, messageCount } = normalizeChatPayload(
    structuredClone(originalPayload),
  );

  const clientModel = payload.model ?? 'unknown';
  const isStream = payload.stream ?? false;
  const ctx = buildRouteContext(clientModel, isStream);
  const turn = startTurn({
    route: 'chat',
    clientModel,
    backend: ctx.backend,
    stream: isStream,
    clientRequest: originalPayload,
    requestHeaders: Object.fromEntries(req.headers.entries()),
    targetUrl: ctx.targetUrl,
    upstreamModel: ctx.upstreamModel,
    metadata: { messageCount },
  });

  logRouteContext('chat', ctx, `messages=${messageCount}`);

  if (ctx.backend !== 'responses') {
    payload.messages = thinkingCache.inject(payload.messages ?? []);
  }

  if (ctx.backend === 'openai') return handleOpenaiBackend(ctx, payload, turn, originalPayload);
  if (ctx.backend === 'responses') return handleResponsesBackend(ctx, payload, turn, originalPayload);
  if (ctx.backend === 'gemini') return handleGeminiBackend(ctx, payload, turn, originalPayload);
  return handleAnthropicBackend(ctx, payload, turn, originalPayload);
}

function normalizeChatPayload(
  payload: JsonDict,
): { payload: JsonDict; messageCount: number } {
  let messageCount = (payload.messages ?? []).length;

  if (messageCount === 0 && 'input' in payload) {
    console.log('[chat] Detected Responses format, converting to CC');
    payload = responsesToCc(payload);
    messageCount = (payload.messages ?? []).length;
  } else if (messageCount === 0) {
    console.warn('[chat] Empty messages, fields:', Object.keys(payload));
  }

  return { payload, messageCount };
}

// ─── OpenAI Backend ──────────────────────────────────────

function handleOpenaiBackend(
  ctx: RouteContext,
  payload: JsonDict,
  turn: TurnContext | null,
  originalPayload: JsonDict,
): Response {
  payload = normalizeRequest(payload, ctx.upstreamModel);
  payload = injectInstructionsCc(payload, ctx.customInstructions, ctx.instructionsPosition);

  const { url, headers } = buildOpenaiTarget(ctx);
  payload = applyBodyModifications(payload, ctx.bodyModifications);
  const modifiedHeaders = applyHeaderModifications(headers, ctx.headerModifications);

  if (ctx.isStream) {
    return handleOpenaiStream(ctx, payload, url, modifiedHeaders, turn);
  }
  return handleOpenaiNonStream(ctx, payload, url, modifiedHeaders, turn, originalPayload) as any;
}

async function handleOpenaiNonStream(
  ctx: RouteContext,
  payload: JsonDict,
  url: string,
  headers: Record<string, string>,
  turn: TurnContext | null,
  originalPayload: JsonDict,
): Promise<Response> {
  payload.stream = false;
  attachUpstreamRequest(turn, payload, headers);
  const [resp, err] = await forwardRequest(url, new Headers(headers), payload);
  if (err) {
    attachError(turn, { stage: 'forward_request', message: 'upstream request failed' });
    finalizeTurn(turn);
    return err;
  }

  const raw = resp;
  attachUpstreamResponse(turn, raw);

  const data = fixResponse(raw);
  return finalizeChatResponse(ctx, data, turn, originalPayload, 'openai fixed');
}

function handleOpenaiStream(
  ctx: RouteContext,
  payload: JsonDict,
  url: string,
  headers: Record<string, string>,
  turn: TurnContext | null,
): Response {
  payload.stream = true;

  async function* generate(): AsyncGenerator<string> {
    attachUpstreamRequest(turn, payload, headers);
    const [resp, err] = await forwardRequest(url, new Headers(headers), payload, true);
    if (err || !resp) {
      const errMsg = err ? 'upstream error' : 'no response body';
      attachError(turn, { stage: 'forward_request', message: errMsg });
      setStreamSummary(turn, { status: 'error' });
      finalizeTurn(turn);
      yield chatErrorChunk(errMsg);
      return;
    }

    const thinkExtractor = new ThinkTagExtractor();
    let chunkCount = 0;
    let lastUsage: any = null;
    const clientChunks: any[] = [];

    for await (const chunk of iterOpenaiSse(resp)) {
      if (chunk === null) {
        const closeChunk = thinkExtractor.finalize();
        if (closeChunk) {
          clientChunks.push(closeChunk);
          appendClientEvent(turn, { type: 'chat_chunk', data: closeChunk });
          yield sseDataMessage(JSON.stringify(closeChunk));
        }
        appendClientEvent(turn, { type: 'done' });
        yield sseDataMessage('[DONE]');
        usageTracker.record(ctx.clientModel, lastUsage);
        setStreamSummary(turn, { chunkCount, clientChunkCount: clientChunks.length, usage: lastUsage });
        finalizeTurn(turn, { usage: lastUsage });
        return;
      }

      appendUpstreamEvent(turn, { type: 'openai_chunk', data: chunk });
      if (chunk.usage) lastUsage = chunk.usage;

      const fixed = fixStreamChunk(chunk);
      fixed.model = ctx.clientModel;

      for (const out of thinkExtractor.processChunk(fixed)) {
        clientChunks.push(out);
        appendClientEvent(turn, { type: 'chat_chunk', data: out });
        yield sseDataMessage(JSON.stringify(out));
      }

      chunkCount++;
    }

    usageTracker.record(ctx.clientModel, lastUsage);
    setStreamSummary(turn, {
      chunkCount,
      clientChunkCount: clientChunks.length,
      usage: lastUsage,
      ended_without_done: true,
    });
    finalizeTurn(turn, { usage: lastUsage });
  }

  return sseResponse(generate);
}

// ─── Responses Backend ───────────────────────────────────

function handleResponsesBackend(
  ctx: RouteContext,
  payload: JsonDict,
  turn: TurnContext | null,
  originalPayload: JsonDict,
): Response {
  let responsesPayload = ccToResponsesRequest(payload);
  responsesPayload.model = ctx.upstreamModel;
  responsesPayload = injectInstructionsResponses(responsesPayload, ctx.customInstructions, ctx.instructionsPosition);

  const { url, headers } = buildResponsesTarget(ctx);
  responsesPayload = applyBodyModifications(responsesPayload, ctx.bodyModifications);
  const modifiedHeaders = applyHeaderModifications(headers, ctx.headerModifications);

  if (ctx.isStream) {
    return handleResponsesStream(ctx, responsesPayload, url, modifiedHeaders, turn);
  }
  return handleResponsesNonStream(ctx, responsesPayload, url, modifiedHeaders, turn, originalPayload) as any;
}

async function handleResponsesNonStream(
  ctx: RouteContext,
  payload: JsonDict,
  url: string,
  headers: Record<string, string>,
  turn: TurnContext | null,
  originalPayload: JsonDict,
): Promise<Response> {
  payload.stream = false;
  attachUpstreamRequest(turn, payload, headers);
  const [resp, err] = await forwardRequest(url, new Headers(headers), payload);
  if (err) {
    attachError(turn, { stage: 'forward_request', message: 'upstream request failed' });
    finalizeTurn(turn);
    return err;
  }

  const raw = resp;
  attachUpstreamResponse(turn, raw);

  const data = responsesToCcResponse(raw, ctx.clientModel);
  return finalizeChatResponse(ctx, data, turn, originalPayload, 'responses→cc');
}

function handleResponsesStream(
  ctx: RouteContext,
  payload: JsonDict,
  url: string,
  headers: Record<string, string>,
  turn: TurnContext | null,
): Response {
  payload.stream = true;
  const converter = new ResponsesToCCStreamConverter(undefined, ctx.clientModel);

  async function* generate(): AsyncGenerator<string> {
    attachUpstreamRequest(turn, payload, headers);
    const [resp, err] = await forwardRequest(url, new Headers(headers), payload, true);
    if (err || !resp) {
      const errMsg = err ? 'upstream error' : 'no response body';
      attachError(turn, { stage: 'forward_request', message: errMsg });
      setStreamSummary(turn, { status: 'error' });
      finalizeTurn(turn);
      yield chatErrorChunk(errMsg);
      return;
    }

    let eventCount = 0;
    const clientChunks: any[] = [];
    let lastUsage: any = null;

    for await (const [eventType, eventData] of iterResponsesSse(resp)) {
      appendUpstreamEvent(turn, { type: eventType, data: eventData });
      const extractedUsage = extractResponsesUsage(eventData);
      if (extractedUsage) {
        lastUsage = {
          prompt_tokens: extractedUsage.input_tokens ?? 0,
          completion_tokens: extractedUsage.output_tokens ?? 0,
          total_tokens: extractedUsage.total_tokens ?? 0,
        };
      }

      for (const chunk of converter.processEvent(eventType, eventData)) {
        clientChunks.push(chunk);
        appendClientEvent(turn, { type: 'chat_chunk', data: chunk });
        if (chunk.usage) lastUsage = chunk.usage;
        yield sseDataMessage(JSON.stringify(chunk));
      }

      eventCount++;
    }

    appendClientEvent(turn, { type: 'done' });
    yield sseDataMessage('[DONE]');
    usageTracker.record(ctx.clientModel, lastUsage);
    setStreamSummary(turn, { eventCount, clientChunkCount: clientChunks.length, usage: lastUsage });
    finalizeTurn(turn, { usage: lastUsage });
  }

  return sseResponse(generate);
}

// ─── Gemini Backend ──────────────────────────────────────

function handleGeminiBackend(
  ctx: RouteContext,
  payload: JsonDict,
  turn: TurnContext | null,
  originalPayload: JsonDict,
): Response {
  payload = injectInstructionsCc(payload, ctx.customInstructions, ctx.instructionsPosition);
  const geminiPayload = ccToGeminiRequest(payload);

  const { url, headers } = buildGeminiTarget(ctx, ctx.isStream);
  const modifiedPayload = applyBodyModifications(geminiPayload, ctx.bodyModifications);
  const modifiedHeaders = applyHeaderModifications(headers, ctx.headerModifications);

  if (ctx.isStream) {
    return handleGeminiStream(ctx, modifiedPayload, url, modifiedHeaders, turn);
  }
  return handleGeminiNonStream(ctx, modifiedPayload, url, modifiedHeaders, turn, originalPayload) as any;
}

async function handleGeminiNonStream(
  ctx: RouteContext,
  payload: JsonDict,
  url: string,
  headers: Record<string, string>,
  turn: TurnContext | null,
  originalPayload: JsonDict,
): Promise<Response> {
  attachUpstreamRequest(turn, payload, headers);
  const [resp, err] = await forwardRequest(url, new Headers(headers), payload);
  if (err) {
    attachError(turn, { stage: 'forward_request', message: 'upstream request failed' });
    finalizeTurn(turn);
    return err;
  }

  const raw = resp;
  attachUpstreamResponse(turn, raw);

  const data = geminiToCcResponse(raw);
  return finalizeChatResponse(ctx, data, turn, originalPayload, 'gemini→cc');
}

function handleGeminiStream(
  ctx: RouteContext,
  payload: JsonDict,
  url: string,
  headers: Record<string, string>,
  turn: TurnContext | null,
): Response {
  const converter = new GeminiStreamConverter();

  async function* generate(): AsyncGenerator<string> {
    attachUpstreamRequest(turn, payload, headers);
    const [resp, err] = await forwardRequest(url, new Headers(headers), payload, true);
    if (err || !resp) {
      const errMsg = err ? 'upstream error' : 'no response body';
      attachError(turn, { stage: 'forward_request', message: errMsg });
      setStreamSummary(turn, { status: 'error' });
      finalizeTurn(turn);
      yield chatErrorChunk(errMsg);
      return;
    }

    let chunkCount = 0;
    const clientChunks: any[] = [];
    let lastUsage: any = null;

    for await (const geminiChunk of iterGeminiSse(resp)) {
      appendUpstreamEvent(turn, { type: 'gemini_chunk', data: geminiChunk });
      const usageMeta = geminiChunk?.usageMetadata;
      if (usageMeta) {
        lastUsage = {
          prompt_tokens: usageMeta.promptTokenCount ?? 0,
          completion_tokens: usageMeta.candidatesTokenCount ?? 0,
          total_tokens: usageMeta.totalTokenCount ?? 0,
        };
      }

      for (const ccChunk of converter.processChunk(geminiChunk)) {
        ccChunk.model = ctx.clientModel;
        clientChunks.push(ccChunk);
        appendClientEvent(turn, { type: 'chat_chunk', data: ccChunk });
        if (ccChunk.usage) lastUsage = ccChunk.usage;
        yield sseDataMessage(JSON.stringify(ccChunk));
      }

      chunkCount++;
    }

    appendClientEvent(turn, { type: 'done' });
    yield sseDataMessage('[DONE]');
    usageTracker.record(ctx.clientModel, lastUsage);
    setStreamSummary(turn, { chunkCount, clientChunkCount: clientChunks.length, usage: lastUsage });
    finalizeTurn(turn, { usage: lastUsage });
  }

  return sseResponse(generate);
}

// ─── Anthropic Backend ───────────────────────────────────

function handleAnthropicBackend(
  ctx: RouteContext,
  payload: JsonDict,
  turn: TurnContext | null,
  originalPayload: JsonDict,
): Response {
  payload.model = ctx.upstreamModel;
  let anthropicPayload = ccToMessagesRequest(payload);
  anthropicPayload = injectInstructionsAnthropic(anthropicPayload, ctx.customInstructions, ctx.instructionsPosition);

  const { url, headers } = buildAnthropicTarget(ctx);
  anthropicPayload = applyBodyModifications(anthropicPayload, ctx.bodyModifications);
  const modifiedHeaders = applyHeaderModifications(headers, ctx.headerModifications);

  if (ctx.isStream) {
    return handleAnthropicStream(ctx, anthropicPayload, url, modifiedHeaders, turn);
  }
  return handleAnthropicNonStream(ctx, anthropicPayload, url, modifiedHeaders, turn, originalPayload) as any;
}

async function handleAnthropicNonStream(
  ctx: RouteContext,
  payload: JsonDict,
  url: string,
  headers: Record<string, string>,
  turn: TurnContext | null,
  originalPayload: JsonDict,
): Promise<Response> {
  payload.stream = false;
  attachUpstreamRequest(turn, payload, headers);
  const [resp, err] = await forwardRequest(url, new Headers(headers), payload);
  if (err) {
    attachError(turn, { stage: 'forward_request', message: 'upstream request failed' });
    finalizeTurn(turn);
    return err;
  }

  const raw = resp;
  attachUpstreamResponse(turn, raw);

  const data = messagesToCcResponse(raw);
  return finalizeChatResponse(ctx, data, turn, originalPayload, 'anthropic→cc');
}

function handleAnthropicStream(
  ctx: RouteContext,
  payload: JsonDict,
  url: string,
  headers: Record<string, string>,
  turn: TurnContext | null,
): Response {
  payload.stream = true;
  const converter = new AnthropicStreamConverter();

  async function* generate(): AsyncGenerator<string> {
    attachUpstreamRequest(turn, payload, headers);
    const [resp, err] = await forwardRequest(url, new Headers(headers), payload, true);
    if (err || !resp) {
      const errMsg = err ? 'upstream error' : 'no response body';
      attachError(turn, { stage: 'forward_request', message: errMsg });
      setStreamSummary(turn, { status: 'error' });
      finalizeTurn(turn);
      yield chatErrorChunk(errMsg);
      return;
    }

    let eventCount = 0;
    const clientChunks: any[] = [];
    let lastUsage: any = null;

    for await (const [eventType, eventData] of iterAnthropicSse(resp)) {
      appendUpstreamEvent(turn, { type: eventType, data: eventData });

      if (eventType === 'message_start') {
        const messageUsage = eventData?.message?.usage;
        if (messageUsage) {
          lastUsage = {
            prompt_tokens: messageUsage.input_tokens ?? 0,
            completion_tokens: 0,
            total_tokens: messageUsage.input_tokens ?? 0,
          };
        }
      } else if (eventType === 'message_delta') {
        const deltaUsage = eventData?.usage;
        if (deltaUsage) {
          const promptTokens = lastUsage?.prompt_tokens ?? 0;
          const completionTokens = deltaUsage.output_tokens ?? 0;
          lastUsage = {
            prompt_tokens: promptTokens,
            completion_tokens: completionTokens,
            total_tokens: promptTokens + completionTokens,
          };
        }
      }

      for (const chunkStr of converter.processEvent(eventType, eventData)) {
        let chunkObj: any;
        try {
          chunkObj = JSON.parse(chunkStr);
          chunkObj.model = ctx.clientModel;
          if (chunkObj.usage) lastUsage = chunkObj.usage;
        } catch {
          chunkObj = chunkStr;
        }

        const out = typeof chunkObj === 'string' ? chunkObj : JSON.stringify(chunkObj);
        clientChunks.push(out);
        appendClientEvent(turn, { type: 'chat_chunk', data: out });
        yield sseDataMessage(out);
      }

      eventCount++;
    }

    appendClientEvent(turn, { type: 'done' });
    yield sseDataMessage('[DONE]');
    usageTracker.record(ctx.clientModel, lastUsage);
    setStreamSummary(turn, { eventCount, clientChunkCount: clientChunks.length, usage: lastUsage });
    finalizeTurn(turn, { usage: lastUsage });
  }

  return sseResponse(generate);
}

// ─── Shared Finalization ─────────────────────────────────

function finalizeChatResponse(
  ctx: RouteContext,
  data: JsonDict,
  turn: TurnContext | null,
  originalPayload: JsonDict,
  _debugLabel: string,
): Response {
  data.model = ctx.clientModel;
  logUsage('chat', data.usage ?? {}, 'prompt_tokens', 'completion_tokens');

  usageTracker.record(ctx.clientModel, data.usage);
  attachClientResponse(turn, data);
  finalizeTurn(turn, { usage: data.usage });

  for (const choice of data.choices ?? []) {
    const msg = choice.message ?? {};
    if (msg.reasoning_content) {
      thinkingCache.storeFromResponse(
        originalPayload.messages ?? [],
        msg.reasoning_content,
      );
      break;
    }
  }

  return new Response(JSON.stringify(data), {
    headers: { 'Content-Type': 'application/json' },
  });
}
