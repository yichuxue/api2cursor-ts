/**
 * 路由: /v1/responses
 *
 * 处理 Cursor 对 GPT、Claude-Opus 等模型发出的 Responses API 请求。
 * 请求会先转换为 Chat Completions 中间表示，再按后端类型分发，最后转换回 Responses 格式。
 */

import { getDebugMode } from '../settings';
import { ccToMessagesRequest, messagesToCcResponse } from '../adapters/cc-anthropic-adapter';
import { GeminiStreamConverter, ccToGeminiRequest, geminiToCcResponse } from '../adapters/cc-gemini-adapter';
import { normalizeRequest, fixResponse, fixStreamChunk } from '../adapters/openai-compat-fixer';
import { ResponsesStreamConverter, ccToResponses, responsesToCc } from '../adapters/responses-cc-adapter';
import {
  buildRouteContext,
  buildOpenaiTarget,
  buildResponsesTarget,
  buildAnthropicTarget,
  buildGeminiTarget,
  injectInstructionsCc,
  injectInstructionsResponses,
  applyBodyModifications,
  applyHeaderModifications,
  responsesErrorEvent,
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
    console.log(`[responses] ${message}`);
  }
}

function extractResponsesUsage(eventData: any): JsonDict | null {
  if (typeof eventData !== 'object' || eventData === null) return null;
  if (typeof eventData.usage === 'object') return eventData.usage;
  const resp = eventData.response;
  if (typeof resp === 'object' && resp?.usage) return resp.usage;
  return null;
}

export async function handleResponses(req: Request): Promise<Response> {
  const originalPayload = await req.json();
  const payload = structuredClone(originalPayload);
  const clientModel = payload.model ?? 'unknown';
  const isStream = payload.stream ?? false;

  const ctx = buildRouteContext(clientModel, isStream);
  const turn = startTurn({
    route: 'responses',
    clientModel,
    backend: ctx.backend,
    stream: isStream,
    clientRequest: originalPayload,
    requestHeaders: Object.fromEntries(req.headers.entries()),
    targetUrl: ctx.targetUrl,
    upstreamModel: ctx.upstreamModel,
  });
  logRouteContext('responses', ctx);

  const ccPayload = buildCcPayload(payload, ctx);

  if (ctx.backend === 'openai') return handleOpenaiBackend(ctx, ccPayload, turn);
  if (ctx.backend === 'responses') return handleResponsesBackend(ctx, payload, turn);
  if (ctx.backend === 'gemini') return handleGeminiBackend(ctx, ccPayload, turn);
  return handleAnthropicBackend(ctx, ccPayload, turn);
}

function buildCcPayload(payload: JsonDict, ctx: RouteContext): JsonDict {
  let ccPayload = responsesToCc(payload);
  ccPayload.model = ctx.upstreamModel;
  ccPayload.messages = thinkingCache.inject(ccPayload.messages ?? []);
  ccPayload = injectInstructionsCc(ccPayload, ctx.customInstructions, ctx.instructionsPosition);
  return ccPayload;
}

// ─── OpenAI Backend ──────────────────────────────────────

function handleOpenaiBackend(ctx: RouteContext, ccPayload: JsonDict, turn: TurnContext | null): Response {
  ccPayload = normalizeRequest(ccPayload);
  const { url, headers } = buildOpenaiTarget(ctx);
  ccPayload = applyBodyModifications(ccPayload, ctx.bodyModifications);
  const modifiedHeaders = applyHeaderModifications(headers, ctx.headerModifications);

  if (ctx.isStream) return handleOpenaiStream(ctx, ccPayload, url, modifiedHeaders, turn);
  return handleOpenaiNonStream(ctx, ccPayload, url, modifiedHeaders, turn) as any;
}

async function handleOpenaiNonStream(
  ctx: RouteContext, ccPayload: JsonDict, url: string, headers: Record<string, string>, turn: TurnContext | null,
): Promise<Response> {
  ccPayload.stream = false;
  attachUpstreamRequest(turn, ccPayload, headers);
  const [resp, err] = await forwardRequest(url, new Headers(headers), ccPayload);
  if (err) { attachError(turn, { stage: 'forward' }); finalizeTurn(turn); return err; }

  const raw = resp;
  attachUpstreamResponse(turn, raw);
  const fixed = fixResponse(raw);
  const responseData = ccToResponses(fixed, ctx.clientModel);
  return finalizeResponsesResponse(responseData, ctx.clientModel, turn, 'openai→responses');
}

function handleOpenaiStream(
  ctx: RouteContext, ccPayload: JsonDict, url: string, headers: Record<string, string>, turn: TurnContext | null,
): Response {
  ccPayload.stream = true;
  const converter = new ResponsesStreamConverter(undefined, ctx.clientModel);

  async function* generate(): AsyncGenerator<string> {
    yield* converter.startEvents();

    attachUpstreamRequest(turn, ccPayload, headers);
    const [resp, err] = await forwardRequest(url, new Headers(headers), ccPayload, true);
    if (err || !resp) {
      attachError(turn, { stage: 'forward' });
      setStreamSummary(turn, { status: 'error' });
      finalizeTurn(turn);
      yield responsesErrorEvent('upstream error');
      return;
    }

    const thinkExtractor = new ThinkTagExtractor();
    let chunkCount = 0;
    const clientEvents: string[] = [];

    for await (const chunk of iterOpenaiSse(resp)) {
      if (chunk === null) {
        const finalized = converter.finalize();
        for (const evt of finalized) {
          clientEvents.push(evt);
          appendClientEvent(turn, { type: 'responses_event', data: evt });
          yield evt;
        }
        usageTracker.record(ctx.clientModel);
        setStreamSummary(turn, { chunkCount, clientEventCount: clientEvents.length });
        finalizeTurn(turn);
        return;
      }

      appendUpstreamEvent(turn, { type: 'openai_chunk', data: chunk });
      const fixed = fixStreamChunk(chunk);

      for (const out of thinkExtractor.processChunk(fixed)) {
        for (const evt of converter.processCcChunk(out)) {
          clientEvents.push(evt);
          appendClientEvent(turn, { type: 'responses_event', data: evt });
          yield evt;
        }
      }
      chunkCount++;
    }
  }

  return sseResponse(generate);
}

// ─── Native Responses Backend ────────────────────────────

function handleResponsesBackend(ctx: RouteContext, payload: JsonDict, turn: TurnContext | null): Response {
  payload = { ...payload };
  payload.model = ctx.upstreamModel;
  const injectedPayload = injectInstructionsResponses(payload, ctx.customInstructions, ctx.instructionsPosition);
  const { url, headers } = buildResponsesTarget(ctx);
  const modifiedPayload = applyBodyModifications(injectedPayload, ctx.bodyModifications);
  const modifiedHeaders = applyHeaderModifications(headers, ctx.headerModifications);

  if (ctx.isStream) return handleResponsesStream(ctx, modifiedPayload, url, modifiedHeaders, turn);
  return handleResponsesNonStream(ctx, modifiedPayload, url, modifiedHeaders, turn) as any;
}

async function handleResponsesNonStream(
  ctx: RouteContext, payload: JsonDict, url: string, headers: Record<string, string>, turn: TurnContext | null,
): Promise<Response> {
  payload.stream = false;
  attachUpstreamRequest(turn, payload, headers);
  const [resp, err] = await forwardRequest(url, new Headers(headers), payload);
  if (err) { attachError(turn, { stage: 'forward' }); finalizeTurn(turn); return err; }

  const responseData = resp;
  attachUpstreamResponse(turn, responseData);
  responseData.model = ctx.clientModel;
  return finalizeResponsesResponse(responseData, ctx.clientModel, turn, 'native responses');
}

function handleResponsesStream(
  ctx: RouteContext, payload: JsonDict, url: string, headers: Record<string, string>, turn: TurnContext | null,
): Response {
  payload.stream = true;
  const converter = new ResponsesStreamConverter(undefined, ctx.clientModel);

  async function* generate(): AsyncGenerator<string> {
    attachUpstreamRequest(turn, payload, headers);
    const [resp, err] = await forwardRequest(url, new Headers(headers), payload, true);
    if (err || !resp) {
      attachError(turn, { stage: 'forward' });
      setStreamSummary(turn, { status: 'error' });
      finalizeTurn(turn);
      yield responsesErrorEvent('upstream error');
      return;
    }

    let eventCount = 0;
    const clientEvents: string[] = [];
    let lastUsage: any = null;

    for await (const [eventType, eventData] of iterResponsesSse(resp)) {
      appendUpstreamEvent(turn, { type: eventType, data: eventData });
      const extractedUsage = extractResponsesUsage(eventData);
      if (extractedUsage) lastUsage = extractedUsage;

      const produced = converter.processResponsesEvent(eventType, eventData);
      for (const evt of produced) {
        clientEvents.push(evt);
        appendClientEvent(turn, { type: 'responses_event', data: evt });
        yield evt;
      }
      eventCount++;
    }

    usageTracker.record(ctx.clientModel, lastUsage, 'input_tokens', 'output_tokens');
    setStreamSummary(turn, { eventCount, clientEventCount: clientEvents.length, usage: lastUsage });
    finalizeTurn(turn, { usage: lastUsage });
  }

  return sseResponse(generate);
}

// ─── Gemini Backend ──────────────────────────────────────

function handleGeminiBackend(ctx: RouteContext, ccPayload: JsonDict, turn: TurnContext | null): Response {
  const geminiPayload = ccToGeminiRequest(ccPayload);
  const { url, headers } = buildGeminiTarget(ctx, ctx.isStream);
  const modifiedPayload = applyBodyModifications(geminiPayload, ctx.bodyModifications);
  const modifiedHeaders = applyHeaderModifications(headers, ctx.headerModifications);

  if (ctx.isStream) return handleGeminiStream(ctx, modifiedPayload, url, modifiedHeaders, turn);
  return handleGeminiNonStream(ctx, modifiedPayload, url, modifiedHeaders, turn) as any;
}

async function handleGeminiNonStream(
  ctx: RouteContext, payload: JsonDict, url: string, headers: Record<string, string>, turn: TurnContext | null,
): Promise<Response> {
  attachUpstreamRequest(turn, payload, headers);
  const [resp, err] = await forwardRequest(url, new Headers(headers), payload);
  if (err) { attachError(turn, { stage: 'forward' }); finalizeTurn(turn); return err; }

  const raw = resp;
  attachUpstreamResponse(turn, raw);
  const ccData = geminiToCcResponse(raw);
  const responseData = ccToResponses(ccData, ctx.clientModel);
  return finalizeResponsesResponse(responseData, ctx.clientModel, turn, 'gemini→responses');
}

function handleGeminiStream(
  ctx: RouteContext, payload: JsonDict, url: string, headers: Record<string, string>, turn: TurnContext | null,
): Response {
  const converter = new ResponsesStreamConverter(undefined, ctx.clientModel);
  const geminiConverter = new GeminiStreamConverter();

  async function* generate(): AsyncGenerator<string> {
    yield* converter.startEvents();

    attachUpstreamRequest(turn, payload, headers);
    const [resp, err] = await forwardRequest(url, new Headers(headers), payload, true);
    if (err || !resp) {
      attachError(turn, { stage: 'forward' });
      setStreamSummary(turn, { status: 'error' });
      finalizeTurn(turn);
      yield responsesErrorEvent('upstream error');
      return;
    }

    let chunkCount = 0;
    const clientEvents: string[] = [];
    let lastUsage: any = null;

    for await (const geminiChunk of iterGeminiSse(resp)) {
      appendUpstreamEvent(turn, { type: 'gemini_chunk', data: geminiChunk });
      const usageMeta = typeof geminiChunk === 'object' ? geminiChunk?.usageMetadata : null;
      if (usageMeta) {
        lastUsage = {
          input_tokens: usageMeta.promptTokenCount ?? 0,
          output_tokens: usageMeta.candidatesTokenCount ?? 0,
          total_tokens: usageMeta.totalTokenCount ?? 0,
        };
      }

      for (const ccChunk of geminiConverter.processChunk(geminiChunk)) {
        for (const evt of converter.processCcChunk(ccChunk)) {
          clientEvents.push(evt);
          appendClientEvent(turn, { type: 'responses_event', data: evt });
          yield evt;
        }
      }
      chunkCount++;
    }

    const finalized = converter.finalize();
    for (const evt of finalized) {
      clientEvents.push(evt);
      appendClientEvent(turn, { type: 'responses_event', data: evt });
      yield evt;
    }
    usageTracker.record(ctx.clientModel, lastUsage, 'input_tokens', 'output_tokens');
    setStreamSummary(turn, { chunkCount, clientEventCount: clientEvents.length, usage: lastUsage });
    finalizeTurn(turn, { usage: lastUsage });
  }

  return sseResponse(generate);
}

// ─── Anthropic Backend ───────────────────────────────────

function handleAnthropicBackend(ctx: RouteContext, ccPayload: JsonDict, turn: TurnContext | null): Response {
  const anthropicPayload = ccToMessagesRequest(ccPayload);
  const { url, headers } = buildAnthropicTarget(ctx);
  const modifiedPayload = applyBodyModifications(anthropicPayload, ctx.bodyModifications);
  const modifiedHeaders = applyHeaderModifications(headers, ctx.headerModifications);

  if (ctx.isStream) return handleAnthropicStream(ctx, modifiedPayload, url, modifiedHeaders, turn);
  return handleAnthropicNonStream(ctx, modifiedPayload, url, modifiedHeaders, turn) as any;
}

async function handleAnthropicNonStream(
  ctx: RouteContext, payload: JsonDict, url: string, headers: Record<string, string>, turn: TurnContext | null,
): Promise<Response> {
  payload.stream = false;
  attachUpstreamRequest(turn, payload, headers);
  const [resp, err] = await forwardRequest(url, new Headers(headers), payload);
  if (err) { attachError(turn, { stage: 'forward' }); finalizeTurn(turn); return err; }

  const raw = resp;
  attachUpstreamResponse(turn, raw);
  const ccData = messagesToCcResponse(raw);
  const responseData = ccToResponses(ccData, ctx.clientModel);
  return finalizeResponsesResponse(responseData, ctx.clientModel, turn, 'anthropic→responses');
}

function handleAnthropicStream(
  ctx: RouteContext, payload: JsonDict, url: string, headers: Record<string, string>, turn: TurnContext | null,
): Response {
  payload.stream = true;
  const converter = new ResponsesStreamConverter(undefined, ctx.clientModel);

  async function* generate(): AsyncGenerator<string> {
    yield* converter.startEvents();

    attachUpstreamRequest(turn, payload, headers);
    const [resp, err] = await forwardRequest(url, new Headers(headers), payload, true);
    if (err || !resp) {
      attachError(turn, { stage: 'forward' });
      setStreamSummary(turn, { status: 'error' });
      finalizeTurn(turn);
      yield responsesErrorEvent('upstream error');
      return;
    }

    let eventCount = 0;
    const clientEvents: string[] = [];

    for await (const [eventType, eventData] of iterAnthropicSse(resp)) {
      appendUpstreamEvent(turn, { type: eventType, data: eventData });
      const produced = converter.processAnthropicEvent(eventType, eventData);
      for (const evt of produced) {
        clientEvents.push(evt);
        appendClientEvent(turn, { type: 'responses_event', data: evt });
        yield evt;
      }
      eventCount++;
    }

    const finalized = converter.finalize();
    for (const evt of finalized) {
      clientEvents.push(evt);
      appendClientEvent(turn, { type: 'responses_event', data: evt });
      yield evt;
    }
    usageTracker.record(ctx.clientModel);
    setStreamSummary(turn, { eventCount, clientEventCount: clientEvents.length });
    finalizeTurn(turn);
  }

  return sseResponse(generate);
}

// ─── Shared Finalization ─────────────────────────────────

function finalizeResponsesResponse(
  responseData: JsonDict,
  clientModel: string,
  turn: TurnContext | null,
  _debugLabel: string,
): Response {
  responseData.model = responseData.model ?? '';
  logUsage('responses', responseData.usage ?? {}, 'input_tokens', 'output_tokens');
  usageTracker.record(clientModel, responseData.usage, 'input_tokens', 'output_tokens');
  attachClientResponse(turn, responseData);
  finalizeTurn(turn, { usage: responseData.usage });
  return new Response(JSON.stringify(responseData), {
    headers: { 'Content-Type': 'application/json' },
  });
}
