/**
 * Usage tracker -- in-memory aggregation
 *
 * Aggregates request counts and token usage by model name.
 * Resets on restart; suitable for lightweight monitoring.
 */


interface _ModelStats {
  requestCount: number;
  inputTokens: number;
  outputTokens: number;
  firstSeen: number;
  lastSeen: number;
}


export class UsageTracker {
  private _stats: Map<string, _ModelStats> = new Map();
  private _startTime: number = Date.now() / 1000;

  /**
   * Record usage for a single request.
   */
  record(
    model: string,
    usage: Record<string, any> | null | undefined,
    inputKey: string = 'prompt_tokens',
    outputKey: string = 'completion_tokens',
  ): void {
    let s = this._stats.get(model);
    if (!s) {
      const now = Date.now() / 1000;
      s = {
        requestCount: 0,
        inputTokens: 0,
        outputTokens: 0,
        firstSeen: now,
        lastSeen: now,
      };
      this._stats.set(model, s);
    }
    s.requestCount++;
    s.lastSeen = Date.now() / 1000;
    if (usage) {
      s.inputTokens += (usage[inputKey] as number) || 0;
      s.outputTokens += (usage[outputKey] as number) || 0;
    }
  }

  /**
   * Return aggregated stats for all models.
   */
  getStats(): Record<string, any> {
    const models: Record<string, any> = {};
    for (const [model, s] of this._stats) {
      models[model] = {
        request_count: s.requestCount,
        input_tokens: s.inputTokens,
        output_tokens: s.outputTokens,
        total_tokens: s.inputTokens + s.outputTokens,
      };
    }
    return {
      uptime_seconds: Math.floor(Date.now() / 1000 - this._startTime),
      models,
    };
  }

  /**
   * Reset all stats.
   */
  reset(): void {
    this._stats.clear();
    this._startTime = Date.now() / 1000;
  }
}

export const usageTracker = new UsageTracker();
