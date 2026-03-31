// config.ts — Port of config.py: environment variable configuration

// Upstream API address
const PROXY_TARGET_URL = process.env.PROXY_TARGET_URL || 'https://api.anthropic.com';
// Upstream API key
const PROXY_API_KEY = process.env.PROXY_API_KEY || '';
// Service listening port
const PROXY_PORT = parseInt(process.env.PROXY_PORT || '3029', 10);
// Request timeout (seconds)
const API_TIMEOUT = parseInt(process.env.API_TIMEOUT || '300', 10);
// Access authentication key; empty means no auth required
const ACCESS_API_KEY = process.env.ACCESS_API_KEY || '';

// Debug mode tiers:
// - off:     disable debugging
// - simple:  console debug logs only
// - verbose: console debug + detailed file logs
const _debugModeRaw = (process.env.DEBUG_MODE || '').trim().toLowerCase();
const _legacyDebug = ['1', 'true', 'yes', 'on'].includes(
  (process.env.DEBUG || '').toLowerCase(),
);
const DEBUG_MODE: 'off' | 'simple' | 'verbose' =
  _debugModeRaw === 'off' || _debugModeRaw === 'simple' || _debugModeRaw === 'verbose'
    ? _debugModeRaw
    : _legacyDebug
      ? 'simple'
      : 'off';

const DEBUG = DEBUG_MODE === 'simple' || DEBUG_MODE === 'verbose';
const VERBOSE_FILE_LOG = DEBUG_MODE === 'verbose';

export const Config = Object.freeze({
  PROXY_TARGET_URL,
  PROXY_API_KEY,
  PROXY_PORT,
  API_TIMEOUT,
  ACCESS_API_KEY,
  DEBUG_MODE,
  DEBUG,
  VERBOSE_FILE_LOG,
});
