/**
 * Think-tag extractor
 *
 * Some upstream APIs (e.g. DeepSeek) wrap thinking content in
 * <think&gt;...&lt;/think&gt; tags, while Cursor expects a
 * `reasoning_content` field. This module extracts think-tag
 * content and converts it to `reasoning_content` in both
 * streaming and non-streaming responses.
 */

import type { JsonDict } from '../types';

const OPEN_TAG = '<' + 'think' + '>';
const CLOSE_TAG = '<' + '/think' + '>';
const OPEN_TAG_LEN = OPEN_TAG.length;    // 7
const CLOSE_TAG_LEN = CLOSE_TAG.length;  // 8

const THINK_RE = /<think([\s\S]*?)<\/think>/g;


/**
 * Extract think tags from text (non-streaming).
 *
 * Returns: [cleaned_content, reasoning_content]
 */
export function extractFromText(content: string): [string, string | null] {
  if (typeof content !== 'string' || !content.includes(OPEN_TAG)) {
    return [content, null];
  }
  THINK_RE.lastIndex = 0;
  const m = THINK_RE.exec(content);
  if (!m) {
    return [content, null];
  }
  const reasoning = m[1].trim();
  const cleaned = (content.slice(0, m.index) + content.slice(m.index + m[0].length)).trim() || null;
  return [cleaned as string | null, reasoning] as [string, string | null];
}


/**
 * Streaming think-tag extractor.
 *
 * Handles <think&gt;...&lt;/think&gt; tags that span multiple chunks,
 * converting text inside tags to `reasoning_content` deltas and text
 * outside tags to regular `content` deltas.
 *
 * Additional handling:
 * - When `content` and `tool_calls` appear in the same chunk, splits
 *   into two separate chunks (Cursor discards content when tool_calls present).
 * - Inserts a newline before the first tool_calls appearance.
 * - If the stream ends with an unclosed think tag, synthesizes a closing chunk.
 */
export class ThinkTagExtractor {
  private _inThinking: boolean = false;
  private _toolCallsSeen: boolean = false;

  /** Process a streaming chunk, returns an array of transformed chunks. */
  processDelta(chunk: JsonDict): JsonDict[] {
    for (const choice of (chunk.choices || []) as JsonDict[]) {
      const delta: JsonDict = choice.delta || {};

      const hasToolCalls = Boolean(delta.tool_calls);
      const hasContent = delta.content != null && delta.content !== '';

      // content and tool_calls together: split into two separate events
      if (hasContent && hasToolCalls) {
        const results: JsonDict[] = [];
        const contentChunk = ThinkTagExtractor._make(chunk, { content: delta.content });
        results.push(...this._processContent(contentChunk, delta.content));
        const tcChunk: JsonDict = {
          id: chunk.id || '',
          object: 'chat.completion.chunk',
          model: chunk.model || '',
          choices: [{
            index: 0,
            delta: { tool_calls: delta.tool_calls },
            finish_reason: choice.finish_reason,
          }],
        };
        results.push(...this._handleToolCallsChunk(tcChunk));
        return results;
      }

      if (hasToolCalls) {
        return this._handleToolCallsChunk(chunk);
      }

      if (delta.reasoning_content) {
        return [chunk];
      }

      const content = delta.content;
      if (content == null || content === '') {
        return [chunk];
      }
      return this._processContent(chunk, content);
    }
    return [chunk];
  }

  /** Called when stream ends. If think tag is still open, returns a closing chunk. */
  finalize(): JsonDict | null {
    if (!this._inThinking) {
      return null;
    }
    this._inThinking = false;
    return {
      id: '',
      object: 'chat.completion.chunk',
      model: '',
      choices: [{
        index: 0,
        delta: { content: '\n' + CLOSE_TAG + '\n\n' },
        finish_reason: null,
      }],
    };
  }

  private _processContent(chunk: JsonDict, content: string): JsonDict[] {
    return this._split(chunk, content);
  }

  private _handleToolCallsChunk(chunk: JsonDict): JsonDict[] {
    const results: JsonDict[] = [];
    if (!this._toolCallsSeen) {
      this._toolCallsSeen = true;
      if (this._inThinking) {
        this._inThinking = false;
        results.push(ThinkTagExtractor._make(chunk, { content: '\n' + CLOSE_TAG + '\n\n' }));
      } else {
        results.push(ThinkTagExtractor._make(chunk, { content: '\n' }));
      }
    } else if (this._inThinking) {
      this._inThinking = false;
      results.push(ThinkTagExtractor._make(chunk, { content: '\n' + CLOSE_TAG + '\n\n' }));
    }
    results.push(chunk);
    return results;
  }

  /** Split text at think-tag boundaries into multiple chunks. */
  private _split(chunk: JsonDict, text: string): JsonDict[] {
    const results: JsonDict[] = [];

    if (this._inThinking) {
      const end = text.indexOf(CLOSE_TAG);
      if (end >= 0) {
        this._inThinking = false;
        if (text.slice(0, end)) {
          results.push(ThinkTagExtractor._make(chunk, { reasoning: text.slice(0, end) }));
        }
        const rest = text.slice(end + CLOSE_TAG_LEN).replace(/^\n+/, '');
        if (rest) {
          results.push(ThinkTagExtractor._make(chunk, { content: rest }));
        }
      } else {
        results.push(ThinkTagExtractor._make(chunk, { reasoning: text }));
      }
    } else {
      const start = text.indexOf(OPEN_TAG);
      if (start >= 0) {
        const before = text.slice(0, start);
        const after = text.slice(start + OPEN_TAG_LEN);
        if (before) {
          results.push(ThinkTagExtractor._make(chunk, { content: before }));
        }
        const end = after.indexOf(CLOSE_TAG);
        if (end >= 0) {
          if (after.slice(0, end)) {
            results.push(ThinkTagExtractor._make(chunk, { reasoning: after.slice(0, end) }));
          }
          const rest = after.slice(end + CLOSE_TAG_LEN).replace(/^\n+/, '');
          if (rest) {
            results.push(ThinkTagExtractor._make(chunk, { content: rest }));
          }
        } else {
          this._inThinking = true;
          if (after) {
            results.push(ThinkTagExtractor._make(chunk, { reasoning: after }));
          }
        }
      } else {
        results.push(chunk);
      }
    }

    return results.length > 0 ? results : [chunk];
  }

  /** Build a new delta chunk from a template, with either content or reasoning. */
  private static _make(template: JsonDict, opts: { content?: string; reasoning?: string }): JsonDict {
    const delta: JsonDict = {};
    if (opts.content != null) {
      delta.content = opts.content;
    }
    if (opts.reasoning != null) {
      delta.reasoning_content = opts.reasoning;
    }
    return {
      id: template.id || '',
      object: 'chat.completion.chunk',
      model: template.model || '',
      choices: [{ index: 0, delta, finish_reason: null }],
    };
  }
}
