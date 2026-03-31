/**
 * Tool argument fixer
 *
 * Fixes common issues in LLM-generated tool call arguments:
 *  - Smart quotes -> ASCII quotes
 *  - file_path -> path field mapping
 *  - StrReplace tool old_string exact-match repair
 *  - Anthropic tool_use block ID and stop_reason fixes
 */

import { existsSync, readFileSync } from 'node:fs';
import { genId } from './http';
import type { JsonDict } from '../types';

// Smart quote character sets
const SMART_DOUBLE: ReadonlySet<string> = new Set([
  '\u00AB', '\u00BB', // angle quotation marks
  '\u201C', '\u201D', // left/right double quotation mark
  '\u275E',           // heavy double comma quotation mark ornament
  '\u201F',           // double high-reversed-9 quotation mark
  '\u201E',           // double low-9 quotation mark
  '\u275D',           // heavy double turned comma quotation mark ornament
]);

const SMART_SINGLE: ReadonlySet<string> = new Set([
  '\u2018', '\u2019', // left/right single quotation mark
  '\u201A',           // single low-9 quotation mark
  '\u201B',           // single high-reversed-9 quotation mark
]);


/**
 * Normalize tool arguments: rename file_path to path.
 */
export function normalizeArgs(args: any): any {
  if (typeof args === 'object' && args !== null && !Array.isArray(args)) {
    if ('file_path' in args && !('path' in args)) {
      args.path = args.file_path;
      delete args.file_path;
    }
  }
  return args;
}


/**
 * Repair StrReplace/search_replace tool exact-match issues.
 *
 * When old_string contains smart quotes that prevent exact matching,
 * uses a fuzzy regex to find the unique match in the file and replaces
 * with the actual content. Only applies when exactly one match is found.
 */
export function repairStrReplaceArgs(toolName: string, args: any): any {
  if (typeof args !== 'object' || args === null || Array.isArray(args)) {
    return args;
  }

  const nameLower = (toolName || '').toLowerCase();
  if (!nameLower.includes('str_replace') && !nameLower.includes('search_replace')) {
    return args;
  }

  const oldStr = args.old_string || args.old_str;
  if (!oldStr) {
    return args;
  }

  const filePath = args.path || args.file_path;
  if (!filePath || !existsSync(filePath)) {
    return args;
  }

  let content: string;
  try {
    content = readFileSync(filePath, 'utf-8');
  } catch {
    return args;
  }

  // Already matches exactly, no repair needed
  if (content.includes(oldStr)) {
    return args;
  }

  // Build fuzzy regex to attempt matching
  const pattern = _buildFuzzyPattern(oldStr);
  const regex = new RegExp(pattern, 'g');
  const matches: RegExpExecArray[] = [];
  let m: RegExpExecArray | null;
  try {
    while ((m = regex.exec(content)) !== null) {
      matches.push(m);
    }
  } catch {
    return args;
  }

  // Only repair when exactly one match (avoid ambiguity)
  if (matches.length !== 1) {
    return args;
  }

  const matched = matches[0][0];
  if ('old_string' in args) {
    args.old_string = matched;
  } else if ('old_str' in args) {
    args.old_str = matched;
  }

  // Also fix smart quotes in new_string
  const newStr = args.new_string || args.new_str;
  if (newStr) {
    const fixed = _replaceSmartQuotes(newStr);
    if ('new_string' in args) {
      args.new_string = fixed;
    } else if ('new_str' in args) {
      args.new_str = fixed;
    }
  }

  return args;
}


/**
 * Fix Anthropic response tool_use blocks:
 * assign missing IDs (format `toolu_` + 24 hex chars),
 * correct stop_reason to 'tool_use'.
 */
export function fixAnthropicToolUse(responseData: any): any {
  if (typeof responseData !== 'object' || responseData === null || Array.isArray(responseData)) {
    return responseData;
  }

  const content = responseData.content;
  if (!Array.isArray(content)) {
    return responseData;
  }

  let hasToolUse = false;
  for (const block of content) {
    if (typeof block === 'object' && block !== null && block.type === 'tool_use') {
      hasToolUse = true;
      if (!block.id) {
        block.id = 'toolu_' + genId().slice(0, 24);
      }
    }
  }

  if (hasToolUse && responseData.stop_reason !== 'tool_use') {
    responseData.stop_reason = 'tool_use';
  }

  return responseData;
}


// --- Internal helpers ---

/**
 * Build a fuzzy regex pattern: smart quotes match either variant,
 * whitespace matches \\s+, backslashes match \\\\{1,2}.
 */
function _buildFuzzyPattern(text: string): string {
  const parts: string[] = [];
  for (const ch of text) {
    if (SMART_DOUBLE.has(ch) || ch === '"') {
      parts.push('["\u00AB\u201C\u201D\u275E\u201F\u201E\u275D\u00BB]');
    } else if (SMART_SINGLE.has(ch) || ch === "'") {
      parts.push("['\u2018\u2019\u201A\u201B]");
    } else if (ch === ' ' || ch === '\t') {
      parts.push('\\s+');
    } else if (ch === '\\') {
      parts.push('\\\\{1,2}');
    } else {
      parts.push(ch.replace(/[.*+?^${}()|[\]<>]/g, '\\$&'));
    }
  }
  return parts.join('');
}

/** Replace smart quotes with ASCII equivalents. */
function _replaceSmartQuotes(text: string): string {
  let result = '';
  for (const ch of text) {
    if (SMART_DOUBLE.has(ch)) {
      result += '"';
    } else if (SMART_SINGLE.has(ch)) {
      result += "'";
    } else {
      result += ch;
    }
  }
  return result;
}
