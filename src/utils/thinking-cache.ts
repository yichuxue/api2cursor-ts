/**
 * Lightweight Thinking cache
 *
 * Pure in-memory cache that saves and restores thinking/reasoning content
 * across multi-turn conversations. Solves the problem where Cursor does
 * not send thinking content back to the API — some models (e.g. reasoning
 * models) degrade without historical thinking context.
 */

import type { JsonDict } from '../types';

const THINK_RE = /<think[\s\S]*?<\/think>/g;
const UNCLOSED_THINK_RE = /<think[\s\S]*$/g;
const TOOL_ID_RE = /[^a-zA-Z0-9_-]/g;
const TTL = 86400; // 24 hours in seconds


export class ThinkingCache {
  private _store: Map<string, [string, number]> = new Map();
  private _writeCount: number = 0;

  /**
   * Iterate assistant messages, inject reasoning_content from cache
   * when missing.
   */
  inject(messages: any[]): any[] {
    const sid = this._sessionId(messages);
    if (!sid) {
      return messages;
    }

    const now = Date.now() / 1000;
    for (const msg of messages) {
      if (msg.role !== 'assistant') {
        continue;
      }
      if (msg.reasoning_content) {
        continue;
      }
      const key = sid + ':' + this._messageHash(msg);
      const entry = this._store.get(key);
      if (entry && (now - entry[1]) < TTL) {
        msg.reasoning_content = entry[0];
      }
    }

    return messages;
  }

  /** Store thinking content from a response into the cache. */
  storeFromResponse(messages: any[], reasoningContent: string): void {
    if (!reasoningContent) {
      return;
    }
    const sid = this._sessionId(messages);
    if (!sid) {
      return;
    }

    const fakeMsg: any = { role: 'assistant', content: '', tool_calls: [] };
    const key = sid + ':' + this._messageHash(fakeMsg);
    this._store.set(key, [reasoningContent, Date.now() / 1000]);
    this._cleanup();
  }

  /** Extract and cache thinking from a complete assistant message. */
  storeAssistantThinking(messages: any[], assistantMsg: any): void {
    const rc = assistantMsg.reasoning_content || '';
    if (!rc) {
      return;
    }
    const sid = this._sessionId(messages);
    if (!sid) {
      return;
    }
    const key = sid + ':' + this._messageHash(assistantMsg);
    this._store.set(key, [rc, Date.now() / 1000]);
    this._cleanup();
  }

  /** Generate session ID from SHA256 hash (first 16 hex chars) of first user + first assistant content. */
  private _sessionId(messages: any[]): string {
    let firstUser = '';
    let firstAssistant = '';

    for (const msg of messages) {
      const role = msg.role || '';
      if (role === 'system' || role === 'developer') {
        continue;
      }
      if (role === 'user' && !firstUser) {
        firstUser = ThinkingCache._normalizeContent(msg.content || '');
      } else if (role === 'assistant' && !firstAssistant) {
        firstAssistant = ThinkingCache._normalizeContent(msg.content || '');
      }
      if (firstUser && firstAssistant) {
        break;
      }
    }

    if (!firstUser || !firstAssistant) {
      return '';
    }

    const raw = firstUser + '|' + firstAssistant;
    const hasher = new Bun.CryptoHasher('sha256');
    hasher.update(raw);
    return hasher.digest('hex').slice(0, 16);
  }

  /** Generate message hash from content + sorted tool call IDs. */
  private _messageHash(msg: any): string {
    const content = ThinkingCache._normalizeContent(msg.content || '');
    const toolIds: string[] = (msg.tool_calls || [])
      .filter((tc: any) => typeof tc === 'object' && tc !== null)
      .map((tc: any) => ThinkingCache._normalizeToolId(tc.id || ''))
      .sort();
    const raw = JSON.stringify({ c: content, t: toolIds });
    const hasher = new Bun.CryptoHasher('sha256');
    hasher.update(raw);
    return hasher.digest('hex').slice(0, 16);
  }

  /** Normalize message content to a plain string, stripping think tags. */
  private static _normalizeContent(content: any): string {
    let text: string;
    if (Array.isArray(content)) {
      const parts: string[] = [];
      for (const p of content) {
        if (typeof p === 'object' && p !== null && p.type === 'text') {
          parts.push(p.text || '');
        } else if (typeof p === 'string') {
          parts.push(p);
        }
      }
      text = parts.join('\n');
    } else if (typeof content === 'string') {
      text = content;
    } else {
      text = content ? String(content) : '';
    }
    // Strip think tags
    text = text.replace(THINK_RE, '');
    text = text.replace(UNCLOSED_THINK_RE, '');
    return text.trim();
  }

  /** Normalize tool call ID by removing non-alphanumeric characters. */
  private static _normalizeToolId(tid: string): string {
    return tid.replace(TOOL_ID_RE, '');
  }

  /** Lazy cleanup of expired entries (triggered every 100 writes when store >= 100 entries). */
  private _cleanup(): void {
    this._writeCount++;
    if (this._writeCount % 100 !== 0 || this._store.size < 100) {
      return;
    }
    const now = Date.now() / 1000;
    for (const [key, [, ts]] of this._store) {
      if ((now - ts) >= TTL) {
        this._store.delete(key);
      }
    }
  }
}

export const thinkingCache = new ThinkingCache();
