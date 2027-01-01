<script setup lang="ts">
/** 一个数字 + 一句解释。统计页和检测页复用。 */
withDefaults(
  defineProps<{
    label: string
    value: string | number
    hint?: string
    tone?: 'plain' | 'ok' | 'warn' | 'bad' | 'mild'
  }>(),
  { hint: '', tone: 'plain' },
)
</script>

<template>
  <div class="stat" :class="tone">
    <div class="stat-label">{{ label }}</div>
    <div class="stat-value">{{ value }}</div>
    <div v-if="hint" class="stat-hint">{{ hint }}</div>
  </div>
</template>

<style scoped>
.stat {
  background: var(--card);
  border: 1px solid var(--line);
  border-left: 3px solid var(--line);
  border-radius: var(--radius);
  padding: 12px 14px;
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.stat.ok {
  border-left-color: var(--ok);
}

.stat.mild {
  border-left-color: var(--accent);
}

.stat.warn {
  border-left-color: var(--warn);
}

.stat.bad {
  border-left-color: var(--bad);
}

.stat-label {
  font-size: 12.5px;
  color: var(--muted);
}

.stat-value {
  font-size: 24px;
  font-weight: 600;
  color: var(--ink);
  font-variant-numeric: tabular-nums;
  line-height: 1.25;
}

.stat-hint {
  font-size: 12px;
  color: var(--muted);
}
</style>
