/**
 * 入口文件 — 启动 Bun HTTP 代理服务
 *
 * 对应 Python 版的 start.py + app.py:
 *   - 加载配置与持久化设置
 *   - 注册所有路由
 *   - 全局鉴权中间件
 *   - JSON 错误处理
 *   - 静态文件服务
 */

import { Config } from './config';
import * as settings from './settings';
import { handleChat } from './routes/chat';
import { handleResponses } from './routes/responses';
import { handleMessages } from './routes/messages';
import {
  adminPage,
  staticFiles,
  listModels,
  adminLogin,
  getSettings,
  updateSettings,
  listMappings,
  addMapping,
  updateMapping,
  deleteMapping,
  getStats,
} from './routes/admin';

// ─── Helpers ──────────────────────────────────────────────

function jsonBody(data: any, status = 200): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

function errorJson(message: string, type: string, status: number): Response {
  return jsonBody({ error: { message, type } }, status);
}

// ─── Auth Middleware ───────────────────────────────────────

const SKIP_AUTH_PREFIXES = ['/health', '/admin', '/static/', '/api/admin'];

function checkAccess(req: Request): Response | null {
  if (!Config.ACCESS_API_KEY) return null;

  const { pathname } = new URL(req.url);
  if (SKIP_AUTH_PREFIXES.some((p) => pathname === p || pathname.startsWith(p))) {
    return null;
  }

  const auth = req.headers.get('Authorization') || '';
  const token = auth.startsWith('Bearer ') ? auth.slice(7) : req.headers.get('x-api-key') || '';
  if (token !== Config.ACCESS_API_KEY) {
    console.warn(`鉴权拒绝: ${pathname}`);
    return errorJson('API 密钥无效', 'authentication_error', 401);
  }
  return null;
}

// ─── Router ───────────────────────────────────────────────

async function handleRequest(req: Request): Promise<Response> {
  const { pathname } = new URL(req.url);
  const method = req.method;

  // Auth check
  const authResult = checkAccess(req);
  if (authResult) return authResult;

  // Health check
  if (pathname === '/health' && method === 'GET') {
    return jsonBody({ status: 'ok', target: settings.getUrl() });
  }

  try {
    // ─── Admin / Static ─────────────────────────────
    if (pathname === '/admin' || pathname === '/admin/') {
      return await adminPage(req);
    }
    if (pathname.startsWith('/static/')) {
      const filename = decodeURIComponent(pathname.slice('/static/'.length));
      return await staticFiles(req, filename);
    }

    // ─── Model list ─────────────────────────────────
    if (pathname === '/v1/models' && method === 'GET') {
      return await listModels(req);
    }

    // ─── Admin API ──────────────────────────────────
    if (pathname === '/api/admin/login' && method === 'POST') {
      return await adminLogin(req);
    }
    if (pathname === '/api/admin/settings' && method === 'GET') {
      return await getSettings(req);
    }
    if (pathname === '/api/admin/settings' && method === 'PUT') {
      return await updateSettings(req);
    }
    if (pathname === '/api/admin/mappings' && method === 'GET') {
      return await listMappings(req);
    }
    if (pathname === '/api/admin/mappings' && method === 'POST') {
      return await addMapping(req);
    }
    if (pathname.startsWith('/api/admin/mappings/') && method === 'PUT') {
      const name = decodeURIComponent(pathname.slice('/api/admin/mappings/'.length));
      return await updateMapping(req, name);
    }
    if (pathname.startsWith('/api/admin/mappings/') && method === 'DELETE') {
      const name = decodeURIComponent(pathname.slice('/api/admin/mappings/'.length));
      return await deleteMapping(req, name);
    }
    if (pathname === '/api/admin/stats' && method === 'GET') {
      return await getStats(req);
    }

    // ─── Proxy Routes ───────────────────────────────
    if (pathname === '/v1/chat/completions' && method === 'POST') {
      return await handleChat(req);
    }
    if (pathname === '/v1/responses' && method === 'POST') {
      return await handleResponses(req);
    }
    if (pathname === '/v1/messages' && method === 'POST') {
      return await handleMessages(req);
    }

    // ─── 404 ────────────────────────────────────────
    return errorJson('未找到', 'not_found', 404);
  } catch (err: any) {
    console.error('未捕获异常:', err);
    return errorJson('服务器内部错误', 'server_error', 500);
  }
}

// ─── Boot ─────────────────────────────────────────────────

settings.load();

const server = Bun.serve({
  port: Config.PROXY_PORT,
  fetch: handleRequest,
});

console.log(`代理服务启动于 0.0.0.0:${Config.PROXY_PORT}`);
console.log(`上游地址: ${Config.PROXY_TARGET_URL}`);
console.log(`管理面板: http://localhost:${Config.PROXY_PORT}/admin`);
