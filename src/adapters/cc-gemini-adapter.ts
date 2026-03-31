/**
 * OpenAI Chat Completions <-> Gemini Contents format conversion
 *
 * Converts CC format requests to Gemini generateContent format,
 * and converts Gemini responses back to CC format.
 * Only supports the outbound direction (CC -> Gemini -> CC).
 */

import { genId } from '../utils/http';
import type { JsonDict } from '../types';

const FINISH_REASON_MAP: Record<string, string> = {
  STOP: 'stop',
  MAX_TOKENS: 'length',
  SAFETY: 'content_filter',
  RECITATION: 'content_filter',
};

// ============================================================
//  Request conversion: CC -> Gemini generateContent
// ============================================================

export function ccToGeminiRequest(payload: JsonDict): JsonDict {
  /** Convert a CC request to a Gemini generateContent request. */
  const messages: JsonDict[] = payload.messages ?? [];
  const systemParts: string[] = [];
  const contents: JsonDict[] = [];

  for (const msg of messages) {
    const role: string = msg.role ?? '';
    if (role === 'system' || role === 'developer') {
      systemParts.push(flattenText(msg.content ?? ''));
      continue;
    }
    const converted = convertMessage(msg);
    if (converted) {
      contents.push(converted);
    }
  }

  const mergedContents = mergeSameRole(contents);

  const result: JsonDict = {
    contents: mergedContents,
    generationConfig: buildGenerationConfig(payload),
  };

  if (systemParts.length > 0) {
    result.systemInstruction = {
      parts: [{ text: systemParts.join('\n\n') }],
    };
  }

  const tools = convertTools(payload.tools);
  if (tools) {
    result.tools = tools;
  }

  return result;
}

// ============================================================
//  Non-streaming response conversion: Gemini -> CC
// ============================================================

export function geminiToCcResponse(
  data: JsonDict,
  requestId?: string | null,
): JsonDict {
  /** Convert a Gemini generateContent response to a CC response. */
  requestId = requestId ?? genId('chatcmpl-');
  const candidates: JsonDict[] = data.candidates ?? [];
  const candidate: JsonDict = candidates[0] ?? {};

  const [contentText, reasoningText, toolCalls] = extractParts(
    candidate?.content?.parts ?? [],
  );

  const finish: string = candidate.finishReason ?? 'STOP';
  let finishReason: string;
  if (toolCalls.length > 0 && finish === 'STOP') {
    finishReason = 'tool_calls';
  } else {
    finishReason = FINISH_REASON_MAP[finish] ?? 'stop';
  }

  const message: JsonDict = { role: 'assistant', content: contentText || null };
  if (reasoningText) {
    message.reasoning_content = reasoningText;
  }
  if (toolCalls.length > 0) {
    message.tool_calls = toolCalls;
  }

  const usage = convertUsage(data.usageMetadata ?? {});

  return {
    id: requestId,
    object: 'chat.completion',
    model: data.modelVersion ?? 'gemini',
    choices: [{ index: 0, message, finish_reason: finishReason }],
    usage,
  };
}

// ============================================================
//  Stream conversion: Gemini SSE -> CC chunks
// ============================================================

export class GeminiStreamConverter {
  /**
   * Convert Gemini SSE chunks one-by-one into CC chunks.
   *
   * Each Gemini streaming SSE data is a complete GenerateContentResponse
   * containing candidates[0].content.parts.
   */

  private _id: string;
  private _toolCallIndex: number = 0;
  private _started: boolean = false;

  constructor(requestId?: string | null) {
    this._id = requestId ?? genId('chatcmpl-');
  }

  processChunk(data: JsonDict): JsonDict[] {
    /** Process a single Gemini SSE chunk, returning a list of CC chunks. */
    const results: JsonDict[] = [];
    const candidates: JsonDict[] = data.candidates ?? [];
    if (candidates.length === 0) {
      return results;
    }

    const candidate = candidates[0];
    const parts: JsonDict[] = candidate?.content?.parts ?? [];

    if (!this._started) {
      this._started = true;
      results.push(this._makeChunk({ role: 'assistant', content: '' }));
    }

    for (const part of parts) {
      if (part.thought && part.text) {
        results.push(this._makeChunk({ reasoning_content: part.text }));
      } else if ('text' in part && !part.thought) {
        results.push(this._makeChunk({ content: part.text }));
      } else if ('functionCall' in part) {
        const fc = part.functionCall;
        results.push(
          this._makeChunk({
            tool_calls: [
              {
                index: this._toolCallIndex,
                id: fc.id ?? genId('call_'),
                type: 'function',
                function: {
                  name: fc.name ?? '',
                  arguments: JSON.stringify(fc.args ?? {}),
                },
              },
            ],
          }),
        );
        this._toolCallIndex += 1;
      }
    }

    const finish: string | undefined = candidate.finishReason;
    if (finish) {
      const hasTools = this._toolCallIndex > 0;
      let fr: string;
      if (hasTools && finish === 'STOP') {
        fr = 'tool_calls';
      } else {
        fr = FINISH_REASON_MAP[finish] ?? 'stop';
      }
      const chunk = this._makeChunk({}, fr);
      const usageMeta = data.usageMetadata;
      if (usageMeta) {
        chunk.usage = convertUsage(usageMeta);
      }
      results.push(chunk);
    }

    return results;
  }

  private _makeChunk(
    delta: JsonDict,
    finishReason?: string | null,
  ): JsonDict {
    const choice: JsonDict = { index: 0, delta };
    if (finishReason) {
      choice.finish_reason = finishReason;
    }
    return {
      id: this._id,
      object: 'chat.completion.chunk',
      model: 'gemini',
      choices: [choice],
    };
  }
}

// ============================================================
//  Request conversion helpers
// ============================================================

function convertMessage(msg: JsonDict): JsonDict | null {
  /** Convert a single CC message to a Gemini Content. */
  const role: string = msg.role ?? '';
  const geminiRole: string = role === 'assistant' ? 'model' : 'user';
  const parts: JsonDict[] = [];

  if (role === 'tool') {
    return {
      role: 'user',
      parts: [
        {
          functionResponse: {
            name: msg.name ?? msg.tool_call_id ?? '',
            response: parseJsonSafe(msg.content ?? ''),
          },
        },
      ],
    };
  }

  if (msg.reasoning_content) {
    parts.push({ text: msg.reasoning_content, thought: true });
  }

  const content = msg.content;
  if (typeof content === 'string' && content) {
    parts.push({ text: content });
  } else if (Array.isArray(content)) {
    for (const block of content) {
      if (typeof block !== 'object' || block === null) continue;
      if (block.type === 'text') {
        parts.push({ text: block.text ?? '' });
      } else if (block.type === 'image_url') {
        const img = convertImagePart(block);
        if (img) {
          parts.push(img);
        }
      }
    }
  }

  for (const tc of msg.tool_calls ?? []) {
    const func = tc.function ?? {};
    parts.push({
      functionCall: {
        name: func.name ?? '',
        args: parseJsonSafe(func.arguments ?? '{}'),
      },
    });
  }

  if (parts.length === 0) {
    return null;
  }
  return { role: geminiRole, parts };
}

function convertImagePart(block: JsonDict): JsonDict | null {
  /** Convert an OpenAI image_url to a Gemini inlineData. */
  const urlData = block.image_url ?? {};
  const url: string =
    typeof urlData === 'object' && urlData !== null
      ? urlData.url ?? ''
      : String(urlData);
  if (url.startsWith('data:')) {
    const sep = ';base64,';
    const idx = url.indexOf(sep);
    const mediaType = idx >= 0 ? url.slice(0, idx) : 'data:';
    const b64 = idx >= 0 ? url.slice(idx + sep.length) : '';
    return {
      inlineData: {
        mimeType: mediaType.replace('data:', '') || 'image/png',
        data: b64,
      },
    };
  }
  return null;
}

function buildGenerationConfig(payload: JsonDict): JsonDict {
  /** Build a Gemini generationConfig from a CC payload. */
  const config: JsonDict = {};
  if ('max_tokens' in payload) {
    config.maxOutputTokens = payload.max_tokens;
  } else if ('max_completion_tokens' in payload) {
    config.maxOutputTokens = payload.max_completion_tokens;
  }
  if ('temperature' in payload) {
    config.temperature = payload.temperature;
  }
  if ('top_p' in payload) {
    config.topP = payload.top_p;
  }
  const stop = payload.stop;
  if (stop) {
    config.stopSequences = Array.isArray(stop) ? stop : [stop];
  }
  return config;
}

function convertTools(
  tools: unknown,
): JsonDict[] | null {
  /** Convert CC tools to Gemini functionDeclarations. */
  if (!Array.isArray(tools) || tools.length === 0) {
    return null;
  }
  const declarations: JsonDict[] = [];
  for (const tool of tools) {
    if (typeof tool !== 'object' || tool === null) continue;
    const func =
      tool.type === 'function' ? tool.function ?? tool : tool;
    if (!('name' in func)) continue;
    const decl: JsonDict = {
      name: func.name ?? '',
      description: func.description ?? '',
    };
    const params = func.parameters;
    if (params) {
      decl.parameters = params;
    }
    declarations.push(decl);
  }
  if (declarations.length === 0) {
    return null;
  }
  return [{ functionDeclarations: declarations }];
}

// ============================================================
//  Response conversion helpers
// ============================================================

function extractParts(
  parts: unknown[],
): [string, string, JsonDict[]] {
  /** Extract text, reasoning content, and tool calls from Gemini parts. */
  let text = '';
  let reasoning = '';
  const toolCalls: JsonDict[] = [];

  for (const part of parts) {
    if (typeof part !== 'object' || part === null) continue;
    const p = part as JsonDict;
    if (p.thought && 'text' in p) {
      reasoning += p.text;
    } else if ('text' in p) {
      text += p.text;
    } else if ('functionCall' in p) {
      const fc = p.functionCall as JsonDict;
      toolCalls.push({
        index: toolCalls.length,
        id: fc.id ?? genId('call_'),
        type: 'function',
        function: {
          name: fc.name ?? '',
          arguments: JSON.stringify(fc.args ?? {}),
        },
      });
    }
  }

  return [text, reasoning, toolCalls];
}

function convertUsage(meta: JsonDict): JsonDict {
  /** Convert Gemini usageMetadata to CC usage. */
  const prompt: number = meta.promptTokenCount ?? 0;
  const candidates: number = meta.candidatesTokenCount ?? 0;
  const thoughts: number = meta.thoughtsTokenCount ?? 0;
  const completion = candidates + thoughts;
  return {
    prompt_tokens: prompt,
    completion_tokens: completion,
    total_tokens: prompt + completion,
  };
}

function mergeSameRole(contents: JsonDict[]): JsonDict[] {
  /** Merge adjacent same-role Gemini contents. */
  if (contents.length === 0) {
    return contents;
  }
  const merged: JsonDict[] = [contents[0]];
  for (let i = 1; i < contents.length; i++) {
    const c = contents[i];
    if (c.role === merged[merged.length - 1].role) {
      merged[merged.length - 1].parts.push(...c.parts);
    } else {
      merged.push(c);
    }
  }
  return merged;
}

function flattenText(content: unknown): string {
  if (typeof content === 'string') {
    return content;
  }
  if (Array.isArray(content)) {
    return content
      .map((p: unknown) =>
        typeof p === 'object' && p !== null && 'text' in p
          ? (p as JsonDict).text ?? ''
          : String(p),
      )
      .join('\n');
  }
  return String(content);
}

function parseJsonSafe(text: unknown): any {
  if (typeof text !== 'string') {
    return text ?? {};
  }
  try {
    return JSON.parse(text);
  } catch {
    return text ? { result: text } : {};
  }
}
