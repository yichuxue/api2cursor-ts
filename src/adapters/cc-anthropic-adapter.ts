/**
 * CC <-> Anthropic Messages protocol adapter
 *
 * Bidirectional adapter between OpenAI Chat Completions and Anthropic Messages:
 *  - Request direction:  CC -> Anthropic Messages
 *  - Response direction: Anthropic Messages -> CC
 *  - Stream direction:   Anthropic SSE events -> CC chunks
 *
 * Not a simple field rename -- handles:
 *  - system message extraction to top-level `system`
 *  - tool_calls / tool_use bidirectional mapping
 *  - tool role / tool_result bidirectional mapping
 *  - image block conversion
 *  - reasoning_content / thinking block mapping
 *  - adjacent same-role message merging (Anthropic requires strict alternation)
 *  - cache_control breakpoint optimization (max 4)
 */

import { genId } from '../utils/http';
import { normalizeArgs, repairStrReplaceArgs, fixAnthropicToolUse } from '../utils/tool-fixer';
import type { JsonDict } from '../types';


// Anthropic stop_reason -> OpenAI finish_reason
const STOP_REASON_MAP: Record<string, string> = {
  'end_turn': 'stop',
  'max_tokens': 'length',
  'tool_use': 'tool_calls',
  'stop_sequence': 'stop',
};


// =====================================================================
//  Request conversion: CC -> Messages
// =====================================================================


/**
 * Convert an OpenAI Chat Completions request to an Anthropic Messages request.
 *
 * - Extracts system messages to top-level `system`
 * - Converts assistant tool_calls to tool_use content blocks
 * - Converts tool role messages to user role with tool_result content blocks
 * - Handles reasoning_content -> thinking block
 * - Merges adjacent same-role messages
 * - Optimizes cache_control breakpoints
 */
export function ccToMessagesRequest(payload: JsonDict): JsonDict {
  const messages: any[] = payload.messages ?? [];
  const anthropicMessages: JsonDict[] = [];
  const systemParts: string[] = [];

  for (const message of messages) {
    const [converted, systemText] = convertRequestMessage(message);
    if (systemText !== null) {
      systemParts.push(systemText);
      continue;
    }
    if (converted !== null) {
      anthropicMessages.push(converted);
    }
  }

  const merged = mergeSameRole(anthropicMessages);
  const result = buildMessagesRequest(payload, merged, systemParts);
  optimizeCacheControl(result);
  return result;
}


// =====================================================================
//  Non-streaming response conversion: Messages -> CC
// =====================================================================


/**
 * Convert an Anthropic Messages non-streaming response to an OpenAI CC response.
 */
export function messagesToCcResponse(data: JsonDict, requestId?: string | null): JsonDict {
  requestId = requestId ?? genId('chatcmpl-');
  data = fixAnthropicToolUse(data);

  const [contentText, reasoningText, toolCalls] = collectResponseParts(data.content ?? []);
  const message = buildCcMessage(contentText, reasoningText, toolCalls);
  const usage: JsonDict = data.usage ?? {};

  return {
    id: requestId,
    object: 'chat.completion',
    model: data.model ?? 'claude',
    choices: [{
      index: 0,
      message: message,
      finish_reason: STOP_REASON_MAP[data.stop_reason ?? 'end_turn'] ?? 'stop',
    }],
    usage: buildCcUsage(
      usage.input_tokens ?? 0,
      usage.output_tokens ?? 0,
    ),
  };
}


// =====================================================================
//  Streaming response conversion: Anthropic SSE -> CC chunks
// =====================================================================


/**
 * Stateful stream converter: Anthropic SSE events -> CC chunks.
 *
 * Maintains:
 *  1. Current request chunk ID
 *  2. Current tool call index
 *  3. Input / output token counts
 */
export class AnthropicStreamConverter {
  private _id: string;
  private _toolIndex: number;
  private _inputTokens: number;
  private _outputTokens: number;

  constructor(requestId?: string | null) {
    this._id = requestId ?? genId('chatcmpl-');
    this._toolIndex = -1;
    this._inputTokens = 0;
    this._outputTokens = 0;
  }

  /**
   * Process a single Anthropic SSE event.
   *
   * Returns an array of serialized CC chunk strings ready to write as SSE data.
   */
  processEvent(eventType: string, eventData: JsonDict): string[] {
    if (eventType === 'message_start') {
      return this._handleMessageStart(eventData);
    }
    if (eventType === 'content_block_start') {
      return this._handleContentBlockStart(eventData);
    }
    if (eventType === 'content_block_delta') {
      return this._handleContentBlockDelta(eventData);
    }
    if (eventType === 'message_delta') {
      return this._handleMessageDelta(eventData);
    }
    return [];
  }

  /** message_start -> assistant role chunk + records input_tokens */
  private _handleMessageStart(eventData: JsonDict): string[] {
    const message: any = eventData.message ?? {};
    this._inputTokens = message?.usage?.input_tokens ?? 0;

    const chunk = this._makeChunk({ delta: { role: 'assistant', content: '' } });
    if (message.model) {
      chunk.model = message.model;
    }
    return [dumpChunk(chunk)];
  }

  /** content_block_start -> opens tool_call slot for tool_use blocks */
  private _handleContentBlockStart(eventData: JsonDict): string[] {
    const block: any = eventData.content_block ?? {};
    if (block.type !== 'tool_use') {
      return [];
    }

    this._toolIndex++;
    return [dumpChunk(this._makeChunk({
      delta: {
        tool_calls: [{
          index: this._toolIndex,
          id: block.id ?? genId('toolu_'),
          type: 'function',
          function: {
            name: block.name ?? '',
            arguments: '',
          },
        }],
      },
    }))];
  }

  /**
   * content_block_delta -> maps text_delta / thinking_delta / input_json_delta
   * to the appropriate CC chunk fields.
   */
  private _handleContentBlockDelta(eventData: JsonDict): string[] {
    const delta: any = eventData.delta ?? {};
    const deltaType: string = delta.type ?? '';

    if (deltaType === 'text_delta' && delta.text) {
      return [dumpChunk(this._makeChunk({ delta: { content: delta.text } }))];
    }

    if (deltaType === 'thinking_delta' && delta.thinking) {
      return [dumpChunk(this._makeChunk({ delta: { reasoning_content: delta.thinking } }))];
    }

    if (deltaType === 'input_json_delta' && delta.partial_json) {
      return [dumpChunk(this._makeChunk({
        delta: {
          tool_calls: [{
            index: this._toolIndex,
            function: { arguments: delta.partial_json },
          }],
        },
      }))];
    }

    return [];
  }

  /** message_delta -> finish_reason + usage chunk */
  private _handleMessageDelta(eventData: JsonDict): string[] {
    const delta: any = eventData.delta ?? {};
    const usage: any = eventData.usage ?? {};
    this._outputTokens = usage.output_tokens ?? 0;

    const chunk = this._makeChunk({
      delta: {},
      finishReason: STOP_REASON_MAP[delta.stop_reason ?? ''] ?? 'stop',
    });
    chunk.usage = buildCcUsage(this._inputTokens, this._outputTokens);
    return [dumpChunk(chunk)];
  }

  /** Build a standard CC chunk object */
  private _makeChunk(opts: { delta: JsonDict; finishReason?: string | null }): JsonDict {
    const choice: JsonDict = { index: 0, delta: opts.delta };
    if (opts.finishReason) {
      choice.finish_reason = opts.finishReason;
    }
    return {
      id: this._id,
      object: 'chat.completion.chunk',
      model: 'claude',
      choices: [choice],
    };
  }
}


/** Serialize a chunk to JSON string for SSE data output */
function dumpChunk(chunk: JsonDict): string {
  return JSON.stringify(chunk);
}


// =====================================================================
//  Request conversion helpers
// =====================================================================


/**
 * Convert a single OpenAI message to an Anthropic message or system text.
 * Returns [anthropicMessage | null, systemText | null].
 */
function convertRequestMessage(message: any): [JsonDict | null, string | null] {
  if (typeof message !== 'object' || message === null || Array.isArray(message)) {
    return [null, null];
  }

  const role: string = message.role ?? '';
  const content: any = message.content ?? '';

  if (role === 'system') {
    return [null, flattenText(content)];
  }
  if (role === 'tool') {
    return [convertToolRoleMessage(message), null];
  }

  const anthropicRole = role === 'assistant' ? 'assistant' : 'user';
  let anthropicContent = convertContent(message);

  if (role === 'assistant' && message.reasoning_content) {
    const thinkingBlock: JsonDict = { type: 'thinking', thinking: message.reasoning_content };
    const blocks = toBlocks(anthropicContent);
    blocks.unshift(thinkingBlock);
    anthropicContent = blocks;
  }

  if (role === 'assistant' && 'tool_calls' in message) {
    anthropicContent = appendToolUseBlocks(anthropicContent, message.tool_calls ?? []);
  }

  if (!anthropicContent && anthropicContent !== 0) {
    return [null, null];
  }
  return [{ role: anthropicRole, content: anthropicContent }, null];
}


/** Convert an OpenAI tool role message to an Anthropic tool_result content block. */
function convertToolRoleMessage(message: JsonDict): JsonDict | null {
  const content: any = message.content ?? '';
  const text = typeof content === 'string'
    ? content
    : JSON.stringify(content);
  const anthropicContent: JsonDict[] = [{
    type: 'tool_result',
    tool_use_id: message.tool_call_id ?? '',
    content: text,
  }];

  if (!anthropicContent) {
    return null;
  }
  return { role: 'user', content: anthropicContent };
}


/** Append OpenAI assistant.tool_calls as Anthropic tool_use content blocks. */
function appendToolUseBlocks(content: any, toolCalls: any[]): JsonDict[] {
  const blocks = toBlocks(content);
  for (const toolCall of toolCalls) {
    if (typeof toolCall !== 'object' || toolCall === null) {
      continue;
    }
    const functionData: any = toolCall.function ?? {};
    blocks.push({
      type: 'tool_use',
      id: toolCall.id ?? genId('toolu_'),
      name: functionData.name ?? '',
      input: parseToolArguments(functionData.arguments ?? '{}'),
    });
  }
  return blocks;
}


/** Assemble the final Anthropic Messages request body. */
function buildMessagesRequest(
  payload: JsonDict,
  anthropicMessages: JsonDict[],
  systemParts: string[],
): JsonDict {
  const result: JsonDict = {
    model: payload.model ?? 'claude-sonnet-4-20250514',
    messages: anthropicMessages,
    // Floor of 8192 to avoid upstream truncation from small defaults.
    max_tokens: Math.max(payload.max_tokens ?? 8192, 8192),
  };

  if (systemParts.length > 0) {
    result.system = systemParts.join('\n\n');
  }
  if ('tools' in payload) {
    result.tools = convertTools(payload.tools);
  }

  for (const key of ['temperature', 'top_p', 'stream'] as const) {
    if (key in payload) {
      result[key] = payload[key];
    }
  }

  return result;
}


// =====================================================================
//  Non-streaming response conversion helpers
// =====================================================================


/**
 * Extract text, thinking content, and tool calls from Anthropic content blocks.
 * Returns [contentText, reasoningText, toolCalls].
 */
function collectResponseParts(contentBlocks: any): [string, string, JsonDict[]] {
  let contentText = '';
  let reasoningText = '';
  const toolCalls: JsonDict[] = [];

  if (!Array.isArray(contentBlocks)) {
    return [contentText, reasoningText, toolCalls];
  }

  for (const block of contentBlocks) {
    if (typeof block !== 'object' || block === null) {
      continue;
    }

    const blockType: string = block.type ?? '';
    if (blockType === 'text') {
      contentText += block.text ?? '';
    } else if (blockType === 'thinking') {
      reasoningText += block.thinking ?? '';
    } else if (blockType === 'tool_use') {
      toolCalls.push(convertToolUseBlock(block, toolCalls.length));
    }
  }

  return [contentText, reasoningText, toolCalls];
}


/** Convert an Anthropic tool_use block to an OpenAI tool_call. */
function convertToolUseBlock(block: JsonDict, index: number): JsonDict {
  const toolName: string = block.name ?? '';
  let inputData: any = block.input ?? {};

  if (typeof inputData === 'object' && inputData !== null && !Array.isArray(inputData)) {
    inputData = normalizeArgs(inputData);
    inputData = repairStrReplaceArgs(toolName, inputData);
  }

  const argumentsText = typeof inputData === 'object' && inputData !== null
    ? JSON.stringify(inputData)
    : String(inputData);

  return {
    index,
    id: block.id ?? genId('toolu_'),
    type: 'function',
    function: {
      name: toolName,
      arguments: argumentsText,
    },
  };
}


/** Build the assistant message object for a CC response. */
function buildCcMessage(contentText: string, reasoningText: string, toolCalls: JsonDict[]): JsonDict {
  const message: JsonDict = {
    role: 'assistant',
    content: contentText || null,
  };
  if (reasoningText) {
    message.reasoning_content = reasoningText;
  }
  if (toolCalls.length > 0) {
    message.tool_calls = toolCalls;
  }
  return message;
}


/** Map Anthropic usage fields to OpenAI usage. */
function buildCcUsage(inputTokens: number, outputTokens: number): JsonDict {
  return {
    prompt_tokens: inputTokens,
    completion_tokens: outputTokens,
    total_tokens: inputTokens + outputTokens,
  };
}


// =====================================================================
//  General helpers
// =====================================================================


/**
 * Parse tool_call.arguments into an object for Anthropic tool_use.input.
 *
 * Anthropic tool_use.input expects an object; if left as a string,
 * upstream would treat it as plain text instead of tool parameters.
 */
function parseToolArguments(arguments_: any): any {
  if (typeof arguments_ !== 'string') {
    return arguments_ ?? {};
  }
  try {
    return JSON.parse(arguments_);
  } catch {
    return {};
  }
}


/** Flatten content to plain text, primarily for system message extraction. */
function flattenText(content: any): string {
  if (typeof content === 'string') {
    return content;
  }
  if (Array.isArray(content)) {
    const parts: string[] = [];
    for (const part of content) {
      if (typeof part === 'string') {
        parts.push(part);
      } else if (typeof part === 'object' && part !== null && part.type === 'text') {
        parts.push(part.text ?? '');
      }
    }
    return parts.join('\n');
  }
  return String(content);
}


/** Convert an OpenAI message content field to Anthropic content format. */
function convertContent(message: JsonDict): any {
  const content: any = message.content;
  if (content === undefined) {
    return '';
  }
  if (content === null) {
    return '';
  }
  if (typeof content === 'string') {
    return content;
  }
  if (!Array.isArray(content)) {
    return String(content);
  }

  const blocks: JsonDict[] = [];
  for (const part of content) {
    const converted = convertContentPart(part);
    if (converted !== null) {
      blocks.push(converted);
    }
  }
  return blocks;
}


/** Convert a single OpenAI content part to an Anthropic block. */
function convertContentPart(part: any): JsonDict | null {
  if (typeof part === 'string') {
    return { type: 'text', text: part };
  }
  if (typeof part !== 'object' || part === null) {
    return null;
  }

  const partType: string = part.type ?? '';
  if (partType === 'text') {
    return { type: 'text', text: part.text ?? '' };
  }
  if (partType === 'image_url') {
    return convertImage(part);
  }
  if (partType === 'image') {
    return part;
  }
  if (partType === 'tool_use' || partType === 'tool_result') {
    return part;
  }
  return null;
}


/** Convert an OpenAI image_url format to an Anthropic image format. */
function convertImage(part: JsonDict): JsonDict {
  const urlData: any = part.image_url;
  const url: string = typeof urlData === 'object' && urlData !== null
    ? (urlData.url ?? '')
    : String(urlData ?? '');

  if (url.startsWith('data:')) {
    const separatorIdx = url.indexOf(';base64,');
    const mediaType = separatorIdx >= 0
      ? url.substring(5, separatorIdx)
      : '';
    const base64Data = separatorIdx >= 0
      ? url.substring(separatorIdx + 8)
      : '';
    return {
      type: 'image',
      source: {
        type: 'base64',
        media_type: mediaType || 'image/png',
        data: base64Data,
      },
    };
  }

  return {
    type: 'image',
    source: {
      type: 'url',
      url,
    },
  };
}


/**
 * Convert OpenAI tools to Anthropic tools format.
 *
 * Supports two input styles:
 *  - Standard OpenAI: {"type": "function", "function": {...}}
 *  - Cursor-style flat: {"name": ..., "input_schema": ...}
 */
function convertTools(tools: any): JsonDict[] {
  if (!Array.isArray(tools)) {
    return [];
  }

  const result: JsonDict[] = [];
  for (const tool of tools) {
    const converted = convertToolDefinition(tool);
    if (converted !== null) {
      result.push(converted);
    }
  }
  return result;
}


/** Convert a single OpenAI or Anthropic-style tool definition to Anthropic tools item. */
function convertToolDefinition(tool: any): JsonDict | null {
  if (typeof tool !== 'object' || tool === null) {
    return null;
  }

  if (tool.type === 'function' && typeof tool.function === 'object' && tool.function !== null) {
    const functionData: any = tool.function;
    return {
      name: functionData.name ?? '',
      description: functionData.description ?? '',
      input_schema: functionData.parameters ?? { type: 'object', properties: {} },
    };
  }

  if ('name' in tool && 'input_schema' in tool) {
    return {
      name: tool.name ?? '',
      description: tool.description ?? '',
      input_schema: tool.input_schema ?? { type: 'object', properties: {} },
    };
  }

  return null;
}


/** Normalize content into a block list. */
function toBlocks(content: any): JsonDict[] {
  if (typeof content === 'string') {
    return content ? [{ type: 'text', text: content }] : [];
  }
  if (Array.isArray(content)) {
    return [...content];
  }
  return content ? [{ type: 'text', text: String(content) }] : [];
}


/**
 * Merge adjacent same-role messages.
 *
 * Anthropic requires strict role alternation, while OpenAI callers may not comply.
 * Only merges adjacent same-role messages with minimal change to satisfy Anthropic constraints.
 */
function mergeSameRole(messages: JsonDict[]): JsonDict[] {
  if (messages.length === 0) {
    return messages;
  }

  const merged: JsonDict[] = [messages[0]];
  for (let i = 1; i < messages.length; i++) {
    const message = messages[i];
    if (message.role === merged[merged.length - 1].role) {
      const previousBlocks = toBlocks(merged[merged.length - 1].content);
      const currentBlocks = toBlocks(message.content);
      merged[merged.length - 1].content = previousBlocks.concat(currentBlocks);
    } else {
      merged.push(message);
    }
  }
  return merged;
}


// =====================================================================
//  Anthropic cache_control optimization
// =====================================================================

const MAX_BREAKPOINTS = 4;
const BLOCK_WINDOW = 20;
const EPHEMERAL: JsonDict = { type: 'ephemeral' };


/**
 * Automatically set optimal Anthropic cache_control breakpoints (max 4).
 *
 * Ported from CursorProxy's ensure_cache_control.go:
 *  1. Normalize all message content to array format
 *  2. Clear all existing cache_control
 *  3. Inject structural anchors (tools tail + system tail)
 *  4. Inject message anchors (last cacheable block + window boundary)
 *  5. Total breakpoints do not exceed 4
 */
export function optimizeCacheControl(request: JsonDict): void {
  normalizeMessageContents(request);
  clearAllCacheControls(request);

  const structural = injectStructuralAnchors(request);
  const remaining = MAX_BREAKPOINTS - structural;
  if (remaining <= 0) {
    return;
  }

  const refs = collectCacheableBlockRefs(request);
  if (refs.length === 0) {
    return;
  }

  const desired = refs.length < BLOCK_WINDOW ? 1 : 2;
  const anchors = Math.min(desired, remaining);

  if (anchors >= 1 && refs.length > 0) {
    refs[refs.length - 1].cache_control = { ...EPHEMERAL };
  }

  if (anchors >= 2 && refs.length > 1) {
    const target = refs.length - BLOCK_WINDOW;
    const idx = pickWindowAnchor(refs, target);
    if (idx !== null && idx !== refs.length - 1) {
      refs[idx].cache_control = { ...EPHEMERAL };
    }
  }
}


/** Normalize all message content to array format. */
function normalizeMessageContents(request: JsonDict): void {
  for (const msg of request.messages ?? []) {
    const content = msg.content;
    if (typeof content === 'string') {
      msg.content = [{ type: 'text', text: content }];
    } else if (content == null) {
      msg.content = [];
    }
  }
}


/** Clear all existing cache_control fields. */
function clearAllCacheControls(request: JsonDict): void {
  for (const tool of request.tools ?? []) {
    delete tool.cache_control;
  }

  const system = request.system;
  if (Array.isArray(system)) {
    for (const block of system) {
      if (typeof block === 'object' && block !== null) {
        delete block.cache_control;
      }
    }
  }

  for (const msg of request.messages ?? []) {
    const content = msg.content;
    if (Array.isArray(content)) {
      for (const block of content) {
        if (typeof block === 'object' && block !== null) {
          delete block.cache_control;
        }
      }
    }
  }
}


/** Inject structural anchors at tools tail and system tail. Returns the count injected. */
function injectStructuralAnchors(request: JsonDict): number {
  let count = 0;

  const tools = request.tools;
  if (Array.isArray(tools) && tools.length > 0) {
    tools[tools.length - 1].cache_control = { ...EPHEMERAL };
    count++;
  }

  const system = request.system;
  if (Array.isArray(system) && system.length > 0) {
    const last = system[system.length - 1];
    if (typeof last === 'object' && last !== null) {
      last.cache_control = { ...EPHEMERAL };
      count++;
    }
  } else if (typeof system === 'string' && system) {
    request.system = [
      { type: 'text', text: system, cache_control: { ...EPHEMERAL } },
    ];
    count++;
  }

  return count;
}


/** Check whether a content block can have cache_control set. */
function isCacheableBlock(block: any): boolean {
  if (typeof block !== 'object' || block === null) {
    return false;
  }
  const blockType: string = block.type ?? '';
  if (blockType === 'thinking' || blockType === 'redacted_thinking') {
    return false;
  }
  if (blockType === 'text' && !block.text) {
    return false;
  }
  return true;
}


/** Collect references to all cacheable blocks across all messages. */
function collectCacheableBlockRefs(request: JsonDict): JsonDict[] {
  const refs: JsonDict[] = [];
  for (const msg of request.messages ?? []) {
    const content = msg.content;
    if (!Array.isArray(content)) {
      continue;
    }
    for (const block of content) {
      if (isCacheableBlock(block)) {
        refs.push(block);
      }
    }
  }
  return refs;
}


/**
 * Pick a window anchor near the target position, preferring left side.
 * Returns the index of the chosen block, or null if none available.
 */
function pickWindowAnchor(refs: JsonDict[], target: number): number | null {
  if (target < 0) {
    target = 0;
  }
  if (target >= refs.length) {
    return null;
  }

  // Search leftward from target
  for (let i = target; i >= 0; i--) {
    if (!('cache_control' in refs[i])) {
      return i;
    }
  }
  // Search rightward from target+1
  for (let i = target + 1; i < refs.length; i++) {
    if (!('cache_control' in refs[i])) {
      return i;
    }
  }
  return null;
}
