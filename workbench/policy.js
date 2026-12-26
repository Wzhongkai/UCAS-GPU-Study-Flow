'use strict';
// Broadcast invalidation only. Every tab reads the effective policy from this local server.
const modelPolicy = {
  labels: { antigravity: 'Agy CLI', codex: 'Codex CLI', deepseek: 'DeepSeek', local: 'Qwen3-4B' },
  order(first) {
    return first === 'local'
      ? ['local']
      : first === 'deepseek'
        ? ['deepseek', 'local']
        : [first, 'deepseek', 'local'];
  },
  route(info) {
    return this.order(info.preferred).filter((name) => info.ready[name]);
  },
  channel: typeof BroadcastChannel === 'function' ? new BroadcastChannel('gpu-flow-settings') : null,
};
