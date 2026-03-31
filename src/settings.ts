// settings.ts — Port of settings.py: persistent configuration management
//
// Uses data/settings.json to store settings editable via the admin panel:
//   - proxy_target_url / proxy_api_key: override env-var global config
//   - model_mappings: Cursor model name -> { upstream_model, backend, target_url, … }
//
// Uses synchronous file I/O (like the Python version) since settings are read
// frequently during request handling and need to be fast.

import { join, dirname } from 'path';
import fs from 'node:fs';
import { Config } from './config';
import type { AppSettings, ModelMapping, ResolvedModel } from './types';

const _ROOT_DIR = dirname(new URL(import.meta.url).pathname);
export const DATA_DIR = join(_ROOT_DIR, '..', 'data');
const SETTINGS_FILE = join(DATA_DIR, 'settings.json');

let _cache: AppSettings | null = null;

const _DEFAULTS: AppSettings = {
  proxy_target_url: '',
  proxy_api_key: '',
  debug_mode: '',
  model_mappings: {},
};

/**
 * Read configuration from the persistent file and refresh the in-memory cache.
 * Falls back to defaults if the file is missing or corrupt.
 */
export function load(): AppSettings {
  if (fs.existsSync(SETTINGS_FILE)) {
    try {
      const raw = JSON.parse(fs.readFileSync(SETTINGS_FILE, 'utf-8'));
      _cache = { ...structuredClone(_DEFAULTS), ...raw } as AppSettings;
    } catch {
      _cache = structuredClone(_DEFAULTS);
    }
  } else {
    _cache = structuredClone(_DEFAULTS);
  }
  return structuredClone(_cache);
}

/**
 * Write the provided data to the persistent file and synchronise the cache.
 */
export function save(data: AppSettings): void {
  fs.mkdirSync(DATA_DIR, { recursive: true });
  _cache = { ...structuredClone(_DEFAULTS), ...data } as AppSettings;
  fs.writeFileSync(SETTINGS_FILE, JSON.stringify(_cache, null, 2));
}

/**
 * Return a deep-clone snapshot of the current settings.
 * Loads from disk on first call.
 */
export function get(): AppSettings {
  if (_cache !== null) {
    return structuredClone(_cache);
  }
  return load();
}

/**
 * Get the effective upstream URL, preferring the persistent setting.
 */
export function getUrl(): string {
  return get().proxy_target_url || Config.PROXY_TARGET_URL;
}

/**
 * Get the effective API key, preferring the persistent setting.
 */
export function getKey(): string {
  return get().proxy_api_key || Config.PROXY_API_KEY;
}

/**
 * Get the effective debug mode, preferring the persistent setting.
 */
export function getDebugMode(): string {
  const mode = (get().debug_mode || '').trim().toLowerCase();
  if (mode === 'off' || mode === 'simple' || mode === 'verbose') return mode;
  return Config.DEBUG_MODE;
}

/**
 * Resolve a model mapping and return full upstream routing info.
 */
export function resolveModel(modelName: string): ResolvedModel {
  const settings = get();
  const mappings = settings.model_mappings || {};
  const baseUrl = getUrl();
  const baseKey = getKey();

  if (modelName in mappings) {
    const m = mappings[modelName];
    let backend = m.backend;
    if (!backend || backend === '' || backend === 'auto') {
      backend = autoDetect(modelName);
    }
    return {
      upstream_model: m.upstream_model || modelName,
      backend: backend as ResolvedModel['backend'],
      target_url: m.target_url || baseUrl,
      api_key: m.api_key || baseKey,
      custom_instructions: m.custom_instructions || '',
      instructions_position: m.instructions_position || 'prepend',
      body_modifications: m.body_modifications || {},
      header_modifications: m.header_modifications || {},
    };
  }

  return {
    upstream_model: modelName,
    backend: autoDetect(modelName),
    target_url: baseUrl,
    api_key: baseKey,
    custom_instructions: '',
    instructions_position: 'prepend',
    body_modifications: {},
    header_modifications: {},
  };
}

/**
 * Infer the default backend protocol from the model name keyword.
 */
function autoDetect(name: string): 'openai' | 'anthropic' | 'gemini' | 'responses' {
  const lower = (name || '').toLowerCase();
  if (lower.includes('claude') || lower.includes('anthropic')) return 'anthropic';
  if (lower.includes('gemini')) return 'gemini';
  return 'openai';
}
