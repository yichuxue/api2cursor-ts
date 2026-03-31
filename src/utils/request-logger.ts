/**
 * 对话级文件日志
 *
 * 将同一段多轮对话聚合到一个 JSON 文件中。
 * 仅在 verbose 日志模式开启时记录。
 * 日志目录: data/conversations/YYYY-MM-DD/{conversation_id}.json
 */

import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { getDebugMode } from '../settings';
import { DATA_DIR } from '../settings';
import { genId } from './http';

const LOG_DIR = path.join(DATA_DIR, 'conversations');
const STREAM_KEEP_HEAD = 12;
const STREAM_KEEP_TAIL = 12;

interface StreamTrace {
  upstream_events: any[];
  client_events: any[];
  upstream_total: number;
  client_total: number;
  upstream_dropped: number;
  client_dropped: number;
  summary: Record<string, any>;
}

export interface TurnContext {
  conversation_id: string;
  turn_id: string;
  route: string;
  client_model: string;
  backend: string;
  stream: boolean;
  target_url: string;
  upstream_model: string;
  started_at: string;
  updated_at: string;
  request_headers: Record<string, any>;
  client_request: any;
  metadata: Record<string, any>;
  upstream_request: any;
  upstream_response: any;
  client_response: any;
  stream_trace: StreamTrace;
  error: any;
  usage?: any;
  duration_ms?: number;
}

export function startTurn(opts: {
  route: string;
  clientModel: string;
  backend: string;
  stream: boolean;
  clientRequest: any;
  requestHeaders?: Record<string, any>;
  targetUrl?: string;
  upstreamModel?: string;
  metadata?: Record<string, any>;
}): TurnContext | null {
  if (getDebugMode() !== 'verbose') return null;

  const now = new Date().toISOString();
  const conversationId = getConversationId(opts.route, opts.clientRequest);
  return {
    conversation_id: conversationId,
    turn_id: genId('turn_'),
    route: opts.route,
    client_model: opts.clientModel,
    backend: opts.backend,
    stream: opts.stream,
    target_url: opts.targetUrl ?? '',
    upstream_model: opts.upstreamModel ?? '',
    started_at: now,
    updated_at: now,
    request_headers: sanitizeHeaders(opts.requestHeaders ?? {}),
    client_request: deepCopyJsonable(opts.clientRequest),
    metadata: deepCopyJsonable(opts.metadata ?? {}),
    upstream_request: null,
    upstream_response: null,
    client_response: null,
    stream_trace: {
      upstream_events: [],
      client_events: [],
      upstream_total: 0,
      client_total: 0,
      upstream_dropped: 0,
      client_dropped: 0,
      summary: {},
    },
    error: null,
  };
}

export function getConversationId(route: string, payload: any): string {
  const explicit = pickExplicitConversationId(payload);
  if (explicit) return safeId(explicit);

  const seed = conversationSeed(route, payload);
  const digest = crypto.createHash('sha256').update(seed).digest('hex').slice(0, 24);
  return `conv_${digest}`;
}

export function attachUpstreamRequest(
  turn: TurnContext | null,
  payload: any,
  headers?: Record<string, any>,
): void {
  if (!turn) return;
  turn.upstream_request = {
    headers: sanitizeHeaders(headers ?? {}),
    body: deepCopyJsonable(payload),
  };
  touch(turn);
}

export function attachUpstreamResponse(turn: TurnContext | null, responseData: any): void {
  if (!turn) return;
  turn.upstream_response = deepCopyJsonable(responseData);
  touch(turn);
}

export function attachClientResponse(turn: TurnContext | null, responseData: any): void {
  if (!turn) return;
  turn.client_response = deepCopyJsonable(responseData);
  touch(turn);
}

export function appendUpstreamEvent(turn: TurnContext | null, event: any): void {
  if (!turn) return;
  appendStreamEvent(turn.stream_trace, 'upstream', deepCopyJsonable(event));
  touch(turn);
}

export function appendClientEvent(turn: TurnContext | null, event: any): void {
  if (!turn) return;
  appendStreamEvent(turn.stream_trace, 'client', deepCopyJsonable(event));
  touch(turn);
}

export function setStreamSummary(turn: TurnContext | null, summary: Record<string, any>): void {
  if (!turn) return;
  turn.stream_trace.summary = deepCopyJsonable(summary);
  touch(turn);
}

export function attachError(turn: TurnContext | null, error: any): void {
  if (!turn) return;
  turn.error = deepCopyJsonable(error);
  touch(turn);
}

export function finalizeTurn(
  turn: TurnContext | null,
  opts: { usage?: any; durationMs?: number } = {},
): void {
  if (!turn || getDebugMode() !== 'verbose') return;

  turn.updated_at = new Date().toISOString();
  turn.duration_ms = opts.durationMs ?? 0;
  if (opts.usage !== undefined) {
    turn.usage = deepCopyJsonable(opts.usage);
  }

  const trace = turn.stream_trace;
  const summary = trace.summary;
  summary.upstream_total = trace.upstream_total;
  summary.client_total = trace.client_total;
  summary.upstream_dropped = trace.upstream_dropped;
  summary.client_dropped = trace.client_dropped;
  if (trace.upstream_dropped || trace.client_dropped) {
    summary.truncated = true;
  }

  writeTurn(deepCopyJsonable(turn));
}

export function sanitizeHeaders(headers: Record<string, any>): Record<string, any> {
  const sanitized: Record<string, any> = {};
  for (const [key, value] of Object.entries(headers)) {
    const keyLower = key.toLowerCase();
    if (['authorization', 'x-api-key', 'api-key', 'x-goog-api-key'].includes(keyLower)) {
      sanitized[key] = maskSecret(value);
    } else {
      sanitized[key] = value;
    }
  }
  return sanitized;
}

export function deepCopyJsonable(value: any): any {
  try {
    return structuredClone(value);
  } catch {
    try {
      return JSON.parse(JSON.stringify(value));
    } catch {
      return String(value);
    }
  }
}

// ─── 内部函数 ──────────────────────────────────

function writeTurn(turn: TurnContext): void {
  try {
    const conversationId = turn.conversation_id;
    const dateStr = turn.started_at.slice(0, 10);
    const dayDir = path.join(LOG_DIR, dateStr);
    fs.mkdirSync(dayDir, { recursive: true });
    const filepath = path.join(dayDir, `${conversationId}.json`);

    let doc: Record<string, any>;
    if (fs.existsSync(filepath)) {
      doc = JSON.parse(fs.readFileSync(filepath, 'utf-8'));
    } else {
      doc = {
        conversation_id: conversationId,
        route: turn.route ?? '',
        created_at: turn.started_at,
        updated_at: turn.updated_at,
        turns: [],
      };
    }

    const turns = doc.turns ?? [];
    let replaced = false;
    for (let i = 0; i < turns.length; i++) {
      if (turns[i].turn_id === turn.turn_id) {
        turns[i] = turn;
        replaced = true;
        break;
      }
    }
    if (!replaced) turns.push(turn);

    doc.updated_at = turn.updated_at;
    doc.last_client_model = turn.client_model ?? '';
    doc.last_backend = turn.backend ?? '';
    doc.turn_count = turns.length;

    fs.writeFileSync(filepath, JSON.stringify(doc, null, 2));
  } catch (e) {
    console.warn('写入对话日志失败:', e);
  }
}

function appendStreamEvent(trace: StreamTrace, kind: string, event: any): void {
  const eventsKey = `${kind}_events` as keyof StreamTrace;
  const totalKey = `${kind}_total` as keyof StreamTrace;
  const droppedKey = `${kind}_dropped` as keyof StreamTrace;

  const events = trace[eventsKey] as any[];
  trace[totalKey] = ((trace[totalKey] as number) ?? 0) + 1;

  if (events.length < STREAM_KEEP_HEAD + STREAM_KEEP_TAIL) {
    events.push(event);
    return;
  }

  const head = events.slice(0, STREAM_KEEP_HEAD);
  const tail = events.slice(STREAM_KEEP_HEAD);
  if (tail.length >= STREAM_KEEP_TAIL) {
    tail.shift();
    trace[droppedKey] = ((trace[droppedKey] as number) ?? 0) + 1;
  }
  tail.push(event);
  (trace as any)[eventsKey] = head.concat(tail);
}

function touch(turn: TurnContext): void {
  turn.updated_at = new Date().toISOString();
}

function pickExplicitConversationId(payload: any): string {
  const candidates = [
    payload?.conversation_id,
    payload?.conversationId,
    payload?.session_id,
    payload?.sessionId,
    payload?.chat_id,
    payload?.chatId,
    typeof payload?.metadata === 'object' ? payload.metadata?.conversation_id : null,
    typeof payload?.metadata === 'object' ? payload.metadata?.session_id : null,
  ];
  for (const item of candidates) {
    if (typeof item === 'string' && item.trim()) return item.trim();
  }
  return '';
}

function conversationSeed(route: string, payload: any): string {
  if (route === 'chat') {
    return 'chat|' + rootSeedFromMessages(payload?.messages ?? []);
  }
  if (route === 'responses') {
    return 'responses|' + rootSeedFromResponsesInput(payload);
  }
  if (route === 'messages') {
    const system = payload?.system ?? '';
    const root = rootSeedFromMessages(payload?.messages ?? []);
    return 'messages|' + String(system) + '|' + root;
  }
  return route + '|' + pickExplicitConversationId(payload);
}

function rootSeedFromMessages(messages: any): string {
  if (!Array.isArray(messages)) return '';

  let firstUser: any = null;
  let firstAssistant: any = null;

  for (const msg of messages) {
    if (typeof msg !== 'object' || msg === null) continue;
    const role = msg.role ?? '';
    if (role === 'system' || role === 'developer') continue;

    const normalized = {
      role,
      content: normalizeContent(msg.content),
      tool_call_id: msg.tool_call_id ?? '',
      tool_calls: Array.isArray(msg.tool_calls)
        ? msg.tool_calls
            .filter((tc: any) => typeof tc === 'object' && tc !== null)
            .map((tc: any) => ({ id: tc.id ?? '', name: tc.function?.name ?? '' }))
        : [],
    };

    if (role === 'user' && firstUser === null) firstUser = normalized;
    else if (role === 'assistant' && firstAssistant === null) firstAssistant = normalized;

    if (firstUser !== null && firstAssistant !== null) break;
  }

  const parts: any[] = [];
  if (firstUser !== null) parts.push(firstUser);
  if (firstAssistant !== null) parts.push(firstAssistant);
  return JSON.stringify(parts);
}

function rootSeedFromResponsesInput(payload: any): string {
  const instructions = payload?.instructions ?? '';
  const inputData = payload?.input ?? [];

  let seedInput: string;
  if (typeof inputData === 'string') {
    seedInput = inputData;
  } else if (Array.isArray(inputData)) {
    seedInput = rootSeedFromResponsesItems(inputData);
  } else {
    seedInput = JSON.stringify(inputData);
  }

  return instructions + '|' + seedInput;
}

function rootSeedFromResponsesItems(items: any[]): string {
  let firstUser: any = null;
  let firstAssistant: any = null;

  for (const item of items) {
    if (typeof item !== 'object' || item === null) continue;
    const itemType = item.type ?? '';
    const role = item.role ?? '';

    if (['message', 'input_text', 'output_text'].includes(itemType)) {
      const normalized = {
        type: itemType,
        role,
        content: normalizeContent(
          item.content ?? item.text ?? item.input_text ?? item.output_text ?? '',
        ),
      };
      if (role === 'user' && firstUser === null) firstUser = normalized;
      else if (role === 'assistant' && firstAssistant === null) firstAssistant = normalized;
    } else if (itemType === 'function_call' && firstAssistant === null) {
      firstAssistant = {
        type: 'function_call',
        name: item.name ?? '',
        call_id: item.call_id ?? '',
      };
    }

    if (firstUser !== null && firstAssistant !== null) break;
  }

  const parts: any[] = [];
  if (firstUser !== null) parts.push(firstUser);
  if (firstAssistant !== null) parts.push(firstAssistant);
  return JSON.stringify(parts);
}

function normalizeContent(content: any): any {
  if (typeof content === 'string') return content;
  if (Array.isArray(content)) {
    return content.map((item) =>
      typeof item === 'object' && item !== null ? item : String(item),
    );
  }
  if (content === null || content === undefined) return '';
  return String(content);
}

function safeId(raw: string): string {
  const cleaned = raw
    .trim()
    .split('')
    .map((ch) => (/[a-zA-Z0-9]/.test(ch) || ch === '-' || ch === '_' || ch === '.' ? ch : '_'))
    .join('');
  return cleaned.slice(0, 120) || genId('conv_');
}

function maskSecret(value: any): string {
  const text = String(value ?? '');
  if (text.length <= 8) return '***';
  return text.slice(0, 4) + '***' + text.slice(-4);
}
