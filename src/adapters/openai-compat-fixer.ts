/**
 * OpenAI compatibility fixer
 *
 * This module handles the "dirty work" in the OpenAI Chat Completions compatibility layer:
 * - Request direction: normalize Cursor's quasi-OpenAI requests into a more standard format
 * - Response direction: normalize upstream's quasi-OpenAI responses into what Cursor can consume
 *
 * The compatibility fixes are centralized here rather than scattered across the routing layer
 * because these rules are fundamentally "protocol cleaning" rather than "request orchestration".
 * The routing layer should only care about where to send the request; fix rules should be
 * unified at the adapter layer to avoid each main chain maintaining its own copy of similar logic.
 */

import { genId } from '../utils/http';
import { extractFromText } from '../utils/think-tag';
import { normalizeArgs, repairStrReplaceArgs } from '../utils/tool-fixer';
import type { JsonDict } from '../types';


// --- Request preprocessing ---


/**
 * Normalize a Cursor-sent OpenAI-style request payload.
 *
 * This function only performs cleanup to make the request look more like standard OpenAI CC.
 * It does not handle routing or network-layer decisions.
 *
 * Current focus areas:
 * 1. Cursor occasionally mixes Anthropic-style content blocks into the CC endpoint;
 *    these must be converted back to OpenAI semantics first.
 * 2. Tool definitions and tool_choice may use Cursor's shorthand notation and need
 *    standardization before being sent upstream.
 */
export function normalizeRequest(payload: JsonDict, upstreamModel?: string): JsonDict {
  if (upstreamModel) {
    payload['model'] = upstreamModel;
  }

  if ('messages' in payload) {
    payload['messages'] = convertAnthropicMessages(payload['messages']);
  }

  if (!('tools' in payload)) {
    return payload;
  }

  payload['tools'] = (payload['tools'] as any[]).map(tool => normalizeToolDefinition(tool));
  normalizeToolChoice(payload);
  return payload;
}


// --- Message compatibility conversion ---


/**
 * Convert Anthropic tool_use/tool_result blocks in messages back to OpenAI-style messages.
 *
 * Cursor in some scenarios sends Anthropic-style content blocks directly to
 * `/v1/chat/completions`. If not converted here, even OpenAI-compatible upstreams
 * may not understand these content blocks.
 */
function convertAnthropicMessages(messages: any): any {
  if (!Array.isArray(messages)) {
    return messages;
  }

  const converted: JsonDict[] = [];
  for (const message of messages) {
    converted.push(...convertSingleMessage(message));
  }
  return converted;
}


/**
 * Convert a single message into one or more OpenAI-style messages.
 */
function convertSingleMessage(message: any): JsonDict[] {
  if (typeof message !== 'object' || message === null || Array.isArray(message)) {
    return [message];
  }

  const content = message.content;
  if (!Array.isArray(content)) {
    return [message];
  }

  const [hasToolUse, hasToolResult] = detectToolBlocks(content);
  if (!hasToolUse && !hasToolResult) {
    return [message];
  }

  const role = message.role || '';
  if (role === 'assistant' && hasToolUse) {
    return [convertAssistantToolUseMessage(content)];
  }
  if (hasToolResult) {
    return convertToolResultMessage(role, content);
  }
  return [message];
}


/**
 * Detect whether content blocks contain Anthropic-style tool_use or tool_result.
 */
function detectToolBlocks(content: any[]): [boolean, boolean] {
  let hasToolUse = false;
  let hasToolResult = false;
  for (const block of content) {
    if (typeof block === 'object' && block !== null && !Array.isArray(block)) {
      if (block.type === 'tool_use') hasToolUse = true;
      if (block.type === 'tool_result') hasToolResult = true;
    }
  }
  return [hasToolUse, hasToolResult];
}


/**
 * Convert assistant tool_use content blocks into OpenAI tool_calls.
 */
function convertAssistantToolUseMessage(content: any[]): JsonDict {
  const textParts: string[] = [];
  const toolCalls: JsonDict[] = [];

  for (const block of content) {
    if (typeof block !== 'object' || block === null || Array.isArray(block)) {
      continue;
    }
    if (block.type === 'text') {
      textParts.push(block.text || '');
    } else if (block.type === 'tool_use') {
      toolCalls.push({
        id: block.id || genId('call_'),
        type: 'function',
        function: {
          name: block.name || '',
          arguments: JSON.stringify(block.input || {}),
        },
      });
    }
  }

  const result: JsonDict = {
    role: 'assistant',
    content: textParts.length > 0 ? textParts.join('\n') : null,
  };
  if (toolCalls.length > 0) {
    result['tool_calls'] = toolCalls;
  }
  return result;
}


/**
 * Split tool_result blocks into OpenAI tool messages, preserving other content blocks.
 */
function convertToolResultMessage(role: string, content: any[]): JsonDict[] {
  const converted: JsonDict[] = [];
  const otherParts: any[] = [];

  for (const block of content) {
    if (typeof block !== 'object' || block === null || Array.isArray(block)) {
      continue;
    }
    if (block.type === 'tool_result') {
      converted.push({
        role: 'tool',
        tool_call_id: block.tool_use_id || '',
        content: stringifyToolResultContent(block.content ?? ''),
      });
    } else {
      otherParts.push(block);
    }
  }

  if (otherParts.length > 0) {
    converted.push({ role, content: otherParts });
  }
  return converted;
}


/**
 * Normalize tool_result content to a string.
 *
 * OpenAI tool message content naturally leans towards strings;
 * Anthropic tool_result allows list blocks.
 * This flattens the content to avoid upstream mistaking structured results for plain message blocks.
 */
function stringifyToolResultContent(content: any): string {
  if (typeof content === 'string') {
    return content;
  }
  if (Array.isArray(content)) {
    return content
      .filter((block: any) => typeof block === 'object' && block !== null && block.type === 'text')
      .map((block: any) => block.text || '')
      .join('\n');
  }
  return String(content);
}


/**
 * Normalize a flat tool definition into standard OpenAI function tool format.
 *
 * Does not proactively filter unknown fields -- only minimal standardization,
 * to avoid prematurely losing extra context provided by the caller in the compatibility layer.
 */
function normalizeToolDefinition(tool: any): any {
  if (typeof tool !== 'object' || tool === null || Array.isArray(tool)) {
    return tool;
  }
  if (tool.type === 'function' && 'function' in tool) {
    return tool;
  }
  if (!('name' in tool)) {
    return tool;
  }
  return {
    type: 'function',
    function: {
      name: tool.name || '',
      description: tool.description || '',
      parameters:
        tool.input_schema ||
        tool.parameters ||
        { type: 'object', properties: {} },
    },
  };
}


/**
 * Normalize tool_choice.
 *
 * Preserves the project's existing mapping convention:
 * - `{"type": "auto"}` -> `"auto"`
 * - `{"type": "any"}`  -> `"required"`
 *
 * This is because some upstreams only accept OpenAI's common string notation,
 * and do not accept the Cursor/Anthropic-style object notation.
 */
function normalizeToolChoice(payload: JsonDict): void {
  const toolChoice = payload['tool_choice'];
  if (typeof toolChoice !== 'object' || toolChoice === null || Array.isArray(toolChoice)) {
    return;
  }
  if (toolChoice.type === 'auto') {
    payload['tool_choice'] = 'auto';
  } else if (toolChoice.type === 'any') {
    payload['tool_choice'] = 'required';
  }
}


// --- Non-streaming response fixes ---


/**
 * Fix an upstream non-streaming OpenAI response.
 */
export function fixResponse(data: any): any {
  if (typeof data !== 'object' || data === null || Array.isArray(data)) {
    return data;
  }

  for (const choice of data.choices || []) {
    fixResponseChoice(choice);
  }
  return data;
}


/**
 * Fix a single non-streaming choice.
 */
function fixResponseChoice(choice: any): void {
  if (typeof choice !== 'object' || choice === null || Array.isArray(choice)) {
    return;
  }

  const message = choice.message || {};
  if (typeof message !== 'object' || message === null || Array.isArray(message)) {
    return;
  }

  promoteReasoningField(message);
  extractReasoningFromContent(message);
  convertLegacyMessageFunctionCall(message, choice);
  fixToolCalls(message, choice);
}


/**
 * Accommodate different upstream naming conventions for the reasoning field.
 */
function promoteReasoningField(container: JsonDict): void {
  if ('reasoningContent' in container && !('reasoning_content' in container)) {
    container['reasoning_content'] = container['reasoningContent'];
    delete container['reasoningContent'];
  }
}


/**
 * Extract reasoning_content from <think&gt;...&lt;/think&gt; tags in content.
 *
 * Some upstreams embed thinking content directly in the content string
 * instead of returning it as a separate reasoning field.
 * This proactively extracts it so Cursor can more reliably display the thinking process.
 */
function extractReasoningFromContent(message: JsonDict): void {
  const content = message['content'] || '';
  if (typeof content !== 'string') {
    return;
  }
  if (!content.includes('<' + 'think>')) {
    return;
  }
  if (message['reasoning_content']) {
    return;
  }

  const [cleaned, reasoning] = extractFromText(content);
  if (!reasoning) {
    return;
  }

  message['reasoning_content'] = reasoning;
  message['content'] = cleaned;
}


/**
 * Upgrade legacy function_call field to tool_calls.
 */
function convertLegacyMessageFunctionCall(message: JsonDict, choice: JsonDict): void {
  if (!('function_call' in message) || 'tool_calls' in message) {
    return;
  }

  const functionCall = message['function_call'] || {};
  delete message['function_call'];
  message['tool_calls'] = [{
    id: genId('call_'),
    type: 'function',
    function: {
      name: functionCall.name || '',
      arguments: functionCall.arguments || '{}',
    },
  }];
  rewriteFunctionCallFinishReason(choice);
}


// --- Streaming chunk fixes ---


/**
 * Fix an upstream streaming OpenAI chunk.
 */
export function fixStreamChunk(data: any): any {
  if (typeof data !== 'object' || data === null || Array.isArray(data)) {
    return data;
  }

  for (const choice of data.choices || []) {
    fixStreamChoice(choice);
  }
  return data;
}


/**
 * Fix a single streaming choice.
 */
function fixStreamChoice(choice: any): void {
  if (typeof choice !== 'object' || choice === null || Array.isArray(choice)) {
    return;
  }

  const delta = choice.delta || {};
  if (typeof delta !== 'object' || delta === null || Array.isArray(delta)) {
    return;
  }

  promoteReasoningField(delta);
  convertLegacyDeltaFunctionCall(delta, choice);
  sanitizeToolCallDeltas(delta);
  ensureStreamToolCalls(delta);
  rewriteFunctionCallFinishReason(choice);
}


/**
 * Upgrade streaming legacy function_call deltas to tool_calls deltas.
 */
function convertLegacyDeltaFunctionCall(delta: JsonDict, choice: JsonDict): void {
  if (!('function_call' in delta) || 'tool_calls' in delta) {
    return;
  }

  const functionCall = delta['function_call'] || {};
  delete delta['function_call'];
  const toolCall: JsonDict = { index: 0, type: 'function', function: {} as JsonDict };
  if ('name' in functionCall) {
    toolCall['id'] = genId('call_');
    (toolCall['function'] as JsonDict)['name'] = functionCall['name'];
  }
  if ('arguments' in functionCall) {
    (toolCall['function'] as JsonDict)['arguments'] = functionCall['arguments'];
  }

  delta['tool_calls'] = [toolCall];
  rewriteFunctionCallFinishReason(choice);
}


/**
 * Clean up empty fields in streaming tool_call deltas.
 *
 * Some OpenAI-compatible providers incorrectly send empty-string id/type/function.name
 * in subsequent tool_calls chunks, causing Cursor to overwrite real values with empty ones.
 * Does not touch function.arguments because an empty string is a valid incremental value.
 */
function sanitizeToolCallDeltas(delta: JsonDict): void {
  for (const tc of (delta['tool_calls'] || []) as JsonDict[]) {
    if (typeof tc !== 'object' || tc === null) {
      continue;
    }
    if ('id' in tc && !String(tc['id']).trim()) {
      delete tc['id'];
    }
    if ('type' in tc && !String(tc['type']).trim()) {
      delete tc['type'];
    }
    const func = tc['function'];
    if (typeof func === 'object' && func !== null && 'name' in func && !String(func['name']).trim()) {
      delete func['name'];
    }
  }
}


/**
 * Fill in minimum required fields for streaming tool_calls.
 *
 * Streaming incremental tool_calls are often incomplete fragments.
 * This only patches index, ID, and type metadata without rewriting
 * arguments content, to preserve incremental concatenation semantics.
 */
function ensureStreamToolCalls(delta: JsonDict): void {
  for (const toolCall of (delta['tool_calls'] || []) as JsonDict[]) {
    if (!('index' in toolCall)) {
      toolCall['index'] = 0;
    }
    const functionData: JsonDict = toolCall['function'] || {};
    if ('id' in toolCall || 'name' in functionData) {
      if (!toolCall['id']) {
        toolCall['id'] = genId('call_');
      }
      if (!('type' in toolCall)) {
        toolCall['type'] = 'function';
      }
    }
  }
}


// --- tool_calls fixes ---


/**
 * Fix tool_calls field in a non-streaming message.
 */
function fixToolCalls(message: JsonDict, choice: JsonDict): void {
  const toolCalls = message['tool_calls'];
  if (!toolCalls) {
    return;
  }

  for (let i = 0; i < (toolCalls as any[]).length; i++) {
    fillToolCallMetadata(toolCalls[i], i);
    normalizeToolCallArguments(toolCalls[i]);
  }

  const finishReason = choice['finish_reason'];
  if (finishReason !== 'tool_calls' && finishReason !== 'function_call') {
    choice['finish_reason'] = 'tool_calls';
  }
}


/**
 * Fill in common metadata for a non-streaming tool_call.
 */
function fillToolCallMetadata(toolCall: JsonDict, index: number): void {
  if (!toolCall['id']) {
    toolCall['id'] = genId('call_');
  }
  if (!('index' in toolCall)) {
    toolCall['index'] = index;
  }
  if (toolCall['type'] !== 'function') {
    toolCall['type'] = 'function';
  }
}


/**
 * Normalize tool_call arguments.
 *
 * Also invokes the tool argument fixer because many compatibility issues
 * are not at the protocol level but in the tool arguments themselves:
 * e.g. file_path/path naming differences, smart quotes, StrReplace exact-match failures, etc.
 */
function normalizeToolCallArguments(toolCall: JsonDict): void {
  const functionData: JsonDict = toolCall['function'] || {};
  const rawArguments = functionData['arguments'] || '{}';

  let arguments_: any;
  try {
    arguments_ = typeof rawArguments === 'string'
      ? JSON.parse(rawArguments)
      : (rawArguments || {});
  } catch {
    arguments_ = {};
  }

  arguments_ = normalizeArgs(arguments_);
  arguments_ = repairStrReplaceArgs(functionData['name'] || '', arguments_);
  functionData['arguments'] = JSON.stringify(arguments_);
}


/**
 * Rewrite legacy finish_reason=function_call to tool_calls.
 */
function rewriteFunctionCallFinishReason(choice: JsonDict): void {
  if (choice['finish_reason'] === 'function_call') {
    choice['finish_reason'] = 'tool_calls';
  }
}
