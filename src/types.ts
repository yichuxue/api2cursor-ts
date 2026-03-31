// types.ts — TypeScript interfaces for the api2cursor-ts project

export type JsonDict = Record<string, any>;

export interface ModelMapping {
  upstream_model: string;
  backend: 'openai' | 'responses' | 'anthropic' | 'gemini' | 'auto';
  target_url: string;
  api_key: string;
  custom_instructions: string;
  instructions_position: 'prepend' | 'append';
  body_modifications: JsonDict;
  header_modifications: JsonDict;
}

export interface AppSettings {
  proxy_target_url: string;
  proxy_api_key: string;
  debug_mode: string;
  model_mappings: Record<string, ModelMapping>;
}

export interface ResolvedModel {
  upstream_model: string;
  backend: 'openai' | 'responses' | 'anthropic' | 'gemini';
  target_url: string;
  api_key: string;
  custom_instructions: string;
  instructions_position: 'prepend' | 'append';
  body_modifications: JsonDict;
  header_modifications: JsonDict;
}

export interface RouteContext {
  clientModel: string;
  upstreamModel: string;
  backend: string;
  targetUrl: string;
  apiKey: string;
  isStream: boolean;
  customInstructions: string;
  instructionsPosition: string;
  bodyModifications: JsonDict;
  headerModifications: JsonDict;
}
