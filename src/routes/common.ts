/**
 * Route-layer shared helpers
 *
 * Centralizes context resolution, upstream target construction, instruction
 * injection, body/header modifications, SSE message assembly, and logging
 * used by multiple data-plane routes (chat, messages, responses, gemini).
 *
 * Ported from routes/common.py.
 */

import type { RouteContext, JsonDict } from '../types';
import { resolveModel } from '../settings';
import {
  buildAnthropicHeaders,
  buildOpenaiHeaders,
  buildGeminiHeaders,
} from '../utils/http';

// ─── Route Context ─────────────────────────────────────

export function buildRouteContext(
  clientModel: string,
  isStream: boolean,
): RouteContext {
  const mapping = resolveModel(clientModel);
  return {
    clientModel,
    upstreamModel: mapping.upstream_model,
    backend: mapping.backend,
    targetUrl: mapping.target_url,
    apiKey: mapping.api_key,
    isStream,
    customInstructions: mapping.custom_instructions,
    instructionsPosition: mapping.instructions_position,
    bodyModifications: mapping.body_modifications,
    headerModifications: mapping.header_modifications,
  };
}

// ─── Target Builders ───────────────────────────────────

export function buildOpenaiTarget(
  ctx: RouteContext,
): [string, Headers] {
  const url = `${ctx.targetUrl.replace(/\/+$/, '')}/v1/chat/completions`;
  const headers = buildOpenaiHeaders(ctx.apiKey);
  return [url, headers];
}

export function buildResponsesTarget(
  ctx: RouteContext,
): [string, Headers] {
  const url = `${ctx.targetUrl.replace(/\/+$/, '')}/v1/responses`;
  const headers = buildOpenaiHeaders(ctx.apiKey);
  return [url, headers];
}

export function buildAnthropicTarget(
  ctx: RouteContext,
): [string, Headers] {
  const url = `${ctx.targetUrl.replace(/\/+$/, '')}/v1/messages`;
  const headers = buildAnthropicHeaders(ctx.apiKey);
  return [url, headers];
}

export function buildGeminiTarget(
  ctx: RouteContext,
  stream: boolean = false,
): [string, Headers] {
  const base = ctx.targetUrl.replace(/\/+$/, '');
  const model = ctx.upstreamModel;
  const url = stream
    ? `${base}/v1/models/${model}:streamGenerateContent?alt=sse`
    : `${base}/v1/models/${model}:generateContent`;
  const headers = buildGeminiHeaders(ctx.apiKey);
  return [url, headers];
}

// ─── SSE Message Helpers ───────────────────────────────

export function sseDataMessage(data: any): string {
  const payload = typeof data === 'string' ? data : JSON.stringify(data);
  return `data: ${payload}\n\n`;
}

export function sseEventMessage(eventType: string, data: any): string {
  const payload = typeof data === 'string' ? data : JSON.stringify(data);
  return `event: ${eventType}\ndata: ${payload}\n\n`;
}

export function chatErrorChunk(
  message: string,
  errorType: string = 'upstream_error',
): string {
  return sseDataMessage({ error: { message, type: errorType } });
}

export function responsesErrorEvent(message: string): string {
  return sseEventMessage('error', { error: message });
}

// ─── Instruction Injection ─────────────────────────────

function mergeText(
  custom: string,
  existing: string,
  position: string,
): string {
  if (!existing) return custom;
  if (position === 'append') return existing + '\n\n' + custom;
  return custom + '\n\n' + existing;
}

export function injectInstructionsAnthropic(
  payload: any,
  instructions: string,
  position: string = 'prepend',
): any {
  if (!instructions) return payload;

  let existing = payload.system || '';
  if (Array.isArray(existing)) {
    existing = existing
      .filter((block: any) => typeof block === 'object' && block !== null && block.type === 'text')
      .map((block: any) => block.text || '')
      .join('\n');
  }
  payload.system = mergeText(instructions, existing, position);

  console.info(`Injected custom instructions into Anthropic system (${instructions.length} chars, ${position})`);
  return payload;
}

export function injectInstructionsCc(
  payload: any,
  instructions: string,
  position: string = 'prepend',
): any {
  if (!instructions) return payload;

  const messages = payload.messages || [];
  if (messages.length > 0 && messages[0].role === 'system') {
    const first = messages[0];
    const original = first.content || '';
    first.content = mergeText(instructions, original, position);
  } else {
    messages.unshift({ role: 'system', content: instructions });
    payload.messages = messages;
  }

  console.info(`Injected custom instructions into CC system message (${instructions.length} chars, ${position})`);
  return payload;
}

export function injectInstructionsResponses(
  payload: any,
  instructions: string,
  position: string = 'prepend',
): any {
  if (!instructions) return payload;

  const existing = payload.instructions || '';
  payload.instructions = mergeText(instructions, existing, position);

  console.info(`Injected custom instructions into Responses instructions (${instructions.length} chars, ${position})`);
  return payload;
}

// ─── Body / Header Modifications ───────────────────────

export function applyBodyModifications(
  payload: any,
  modifications: JsonDict,
): any {
  if (!modifications || !Object.keys(modifications).length) return payload;
  for (const [key, value] of Object.entries(modifications)) {
    if (value === null || value === undefined) {
      delete payload[key];
    } else {
      payload[key] = value;
    }
  }
  console.info(`Applied body_modifications: ${Object.keys(modifications).join(', ')}`);
  return payload;
}

export function applyHeaderModifications(
  headers: Headers,
  modifications: JsonDict,
): Headers {
  if (!modifications || !Object.keys(modifications).length) return headers;
  for (const [key, value] of Object.entries(modifications)) {
    if (value === null || value === undefined) {
      headers.delete(key);
    } else {
      headers.set(key, String(value));
    }
  }
  console.info(`Applied header_modifications: ${Object.keys(modifications).join(', ')}`);
  return headers;
}

// ─── Logging Helpers ──────────────────────────────────────

/**
 * Unified route-level log output to keep log format consistent across
 * different request entry points.
 */
export function logRouteContext(
  routeName: string,
  ctx: RouteContext,
  extra: string = '',
): void {
  const parts = [
    `[${routeName}]`,
    `model=${ctx.clientModel}`,
    `upstream=${ctx.upstreamModel}`,
    `backend=${ctx.backend}`,
    `stream=${ctx.isStream}`,
  ];
  if (extra) parts.push(extra);
  console.info(parts.join(' '));
}

/**
 * Unified token-usage log output.
 *
 * Different protocols use different field names for usage counters; callers
 * pass the relevant key names so this helper stays protocol-agnostic.
 */
export function logUsage(
  routeName: string,
  usage: Record<string, any>,
  inputKey: string,
  outputKey: string,
): void {
  console.info(
    `[${routeName}] Request completed input_tokens=${usage[inputKey] ?? 0} output_tokens=${usage[outputKey] ?? 0}`,
  );
}
