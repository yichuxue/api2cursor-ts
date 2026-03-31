/**
 * Admin panel backend — handler functions for the management interface.
 *
 * Ported from routes/admin.py. Each handler takes a Request (and optional path
 * params) and returns a Promise<Response>. The calling router is responsible
 * for URL-pattern matching; these functions are pure request handlers.
 *
 * Endpoints:
 *   GET  /admin                   — serve admin.html
 *   GET  /static/:filename        — serve static assets
 *   GET  /v1/models               — model list for Cursor
 *   POST /api/admin/login         — validate access key
 *   GET  /api/admin/settings      — read global settings
 *   PUT  /api/admin/settings      — update global settings
 *   GET  /api/admin/mappings      — list model mappings
 *   POST /api/admin/mappings      — add a model mapping
 *   PUT  /api/admin/mappings/:name  — update a model mapping (supports rename)
 *   DELETE /api/admin/mappings/:name — delete a model mapping
 *   GET  /api/admin/stats         — usage tracker stats
 */

import { join, dirname } from 'path';
import * as settings from '../settings';
import { Config } from '../config';
import { usageTracker } from '../utils/usage-tracker';

const _ROOT_DIR = dirname(new URL(import.meta.url).pathname);
const _STATIC_DIR = join(_ROOT_DIR, '..', '..', 'static');

// ─── Helpers ──────────────────────────────────────────────

function jsonResponse(data: any, status: number = 200): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

/**
 * Admin API authentication check.
 *
 * Returns null on success, or an error Response on failure.
 */
function checkAuth(req: Request): Response | null {
  if (!Config.ACCESS_API_KEY) return null;

  const auth = req.headers.get('Authorization') || '';
  const token = auth.startsWith('Bearer ')
    ? auth.slice(7)
    : req.headers.get('x-api-key') || '';

  if (token !== Config.ACCESS_API_KEY) {
    return jsonResponse({ error: 'Unauthorized' }, 401);
  }
  return null;
}

/**
 * Save settings and return a standardised success/error response.
 */
function saveAndRespond(data: settings.AppSettings, logMsg: string): Response {
  try {
    settings.save(data);
  } catch (e: any) {
    console.error(`Save failed: ${e}`);
    return jsonResponse(
      { error: { message: `Save failed: ${e}`, type: 'save_error' } },
      500,
    );
  }
  console.info(logMsg);
  return jsonResponse({ ok: true });
}

/**
 * Parse JSON body from a Request, returning null on failure.
 */
async function parseBody<T = any>(req: Request): Promise<T | null> {
  try {
    return await req.json();
  } catch {
    return null;
  }
}

// ─── Static Pages ─────────────────────────────────────────

/**
 * Serve the admin panel HTML page.
 *   GET /admin
 */
export async function adminPage(_req: Request): Promise<Response> {
  return new Response(Bun.file(join(_STATIC_DIR, 'admin.html')), {
    headers: { 'Content-Type': 'text/html' },
  });
}

/**
 * Serve a static asset file.
 *   GET /static/:filename
 */
export async function staticFiles(
  _req: Request,
  filename: string,
): Promise<Response> {
  const filePath = join(_STATIC_DIR, filename);
  const file = Bun.file(filePath);
  if (!(await file.exists())) {
    return jsonResponse({ error: 'Not found' }, 404);
  }
  return new Response(file);
}

// ─── Model List ───────────────────────────────────────────

/**
 * Return the configured model list for Cursor to discover available models.
 *   GET /v1/models
 */
export async function listModels(_req: Request): Promise<Response> {
  const mappings = settings.get().model_mappings || {};
  const models = Object.entries(mappings).map(([name, info]) => ({
    id: name,
    object: 'model',
    owned_by: (info as any).backend || 'custom',
  }));

  if (models.length === 0) {
    models.push({
      id: 'claude-sonnet-4-5-20250929',
      object: 'model',
      owned_by: 'anthropic',
    });
  }

  return jsonResponse({ object: 'list', data: models });
}

// ─── Login ────────────────────────────────────────────────

/**
 * Validate the admin access key.
 *   POST /api/admin/login
 */
export async function adminLogin(req: Request): Promise<Response> {
  const data = await parseBody(req);
  if (!data) return jsonResponse({ error: 'Invalid JSON' }, 400);

  if (!Config.ACCESS_API_KEY) {
    return jsonResponse({ ok: true, message: 'No auth configured' });
  }
  if ((data as any).key === Config.ACCESS_API_KEY) {
    return jsonResponse({ ok: true });
  }
  return jsonResponse({ ok: false, message: 'Invalid key' }, 401);
}

// ─── Global Settings ──────────────────────────────────────

/**
 * Read the current global proxy settings.
 *   GET /api/admin/settings
 */
export async function getSettings(req: Request): Promise<Response> {
  const err = checkAuth(req);
  if (err) return err;

  const s = settings.get();
  return jsonResponse({
    proxy_target_url: s.proxy_target_url || '',
    proxy_api_key: s.proxy_api_key || '',
    debug_mode: s.debug_mode || '' || Config.DEBUG_MODE,
    env_target_url: Config.PROXY_TARGET_URL,
    env_api_key: Config.PROXY_API_KEY ? '***' : '',
  });
}

/**
 * Update the global upstream URL, API key, or debug mode.
 *   PUT /api/admin/settings
 */
export async function updateSettings(req: Request): Promise<Response> {
  const err = checkAuth(req);
  if (err) return err;

  const data = await parseBody<Record<string, any>>(req);
  if (!data) return jsonResponse({ error: 'Invalid JSON' }, 400);

  const s = settings.get();
  for (const key of ['proxy_target_url', 'proxy_api_key', 'debug_mode'] as const) {
    if (key in data) {
      (s as any)[key] = data[key];
    }
  }
  return saveAndRespond(s, 'Global settings updated');
}

// ─── Model Mapping CRUD ───────────────────────────────────

/**
 * List all model mappings.
 *   GET /api/admin/mappings
 */
export async function listMappings(req: Request): Promise<Response> {
  const err = checkAuth(req);
  if (err) return err;

  return jsonResponse(settings.get().model_mappings || {});
}

/**
 * Add a new model mapping.
 *   POST /api/admin/mappings
 */
export async function addMapping(req: Request): Promise<Response> {
  const err = checkAuth(req);
  if (err) return err;

  const data = await parseBody<Record<string, any>>(req);
  if (!data) return jsonResponse({ error: 'Invalid JSON' }, 400);

  const name = ((data.name as string) || '').trim();
  if (!name) return jsonResponse({ error: 'Name cannot be empty' }, 400);

  const s = settings.get();
  if (!s.model_mappings) s.model_mappings = {};

  s.model_mappings[name] = {
    upstream_model: data.upstream_model || name,
    backend: data.backend || 'auto',
    target_url: data.target_url || '',
    api_key: data.api_key || '',
    custom_instructions: data.custom_instructions || '',
    instructions_position: data.instructions_position || 'prepend',
    body_modifications: data.body_modifications || {},
    header_modifications: data.header_modifications || {},
  };

  return saveAndRespond(s, `Mapping added: ${name}`);
}

/**
 * Update an existing model mapping. Supports renaming.
 *   PUT /api/admin/mappings/:name
 */
export async function updateMapping(
  req: Request,
  name: string,
): Promise<Response> {
  const err = checkAuth(req);
  if (err) return err;

  const data = await parseBody<Record<string, any>>(req);
  if (!data) return jsonResponse({ error: 'Invalid JSON' }, 400);

  const s = settings.get();
  const mappings = s.model_mappings || {};
  if (!(name in mappings)) {
    return jsonResponse({ error: 'Mapping not found' }, 404);
  }

  const newName = ((data.name as string) || name).trim();
  const entry = {
    upstream_model: data.upstream_model || name,
    backend: data.backend || 'auto',
    target_url: data.target_url || '',
    api_key: data.api_key || '',
    custom_instructions: data.custom_instructions || '',
    instructions_position: data.instructions_position || 'prepend',
    body_modifications: data.body_modifications || {},
    header_modifications: data.header_modifications || {},
  };

  if (newName !== name) {
    delete mappings[name];
  }
  mappings[newName] = entry;
  s.model_mappings = mappings;

  return saveAndRespond(s, `Mapping updated: ${name} -> ${newName}`);
}

/**
 * Delete a model mapping.
 *   DELETE /api/admin/mappings/:name
 */
export async function deleteMapping(
  req: Request,
  name: string,
): Promise<Response> {
  const err = checkAuth(req);
  if (err) return err;

  const s = settings.get();
  const mappings = s.model_mappings || {};
  if (name in mappings) {
    delete mappings[name];
    s.model_mappings = mappings;
    return saveAndRespond(s, `Mapping deleted: ${name}`);
  }
  return jsonResponse({ ok: true });
}

// ─── Usage Stats ──────────────────────────────────────────

/**
 * Return runtime usage tracker statistics.
 *   GET /api/admin/stats
 */
export async function getStats(req: Request): Promise<Response> {
  const err = checkAuth(req);
  if (err) return err;

  return jsonResponse(usageTracker.getStats());
}
