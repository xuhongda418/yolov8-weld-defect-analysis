<script setup lang="ts">
/** 帕累托图：柱子是缺陷数，折线是累计占比（SVG 手绘）。 */
import { computed } from 'vue'
import type { ParetoRow } from '../api/client'
import { pct } from '../utils/format'

const props = withDefaults(
  defineProps<{
    rows: ParetoRow[]
    width?: number
    height?: number
  }>(),
  { width: 720, height: 300 },
)

const LEFT = 52
const RIGHT = 56
const TOP = 34

interface Bar {
  x: number
  y: number
  w: number
  h: number
  name: string
  count: number
  share: number
  labelX: number
  labelY: number
  pointX: number
  pointY: number
  cumulative: number
}

const geometry = computed(() => {
  const bottom = props.height - 52
  const span = bottom - TOP
  const plot = props.width - LEFT - RIGHT
  const peak = Math.max(1, ...props.rows.map((row) => Number(row.count) || 0))
  const slot = props.rows.length ? plot / props.rows.length : plot
  const bars: Bar[] = props.rows.map((row, index) => {
    const barHeight = (span * (Number(row.count) || 0)) / peak
    const cumulative = Math.min(1, Math.max(0, Number(row.cumulative) || 0))
    return {
      x: LEFT + index * slot + slot * 0.18,
      y: bottom - barHeight,
      w: slot * 0.64,
      h: Math.max(barHeight, row.count > 0 ? 2 : 0),
      name: row.name || row.cls,
      count: row.count,
      share: row.share,
      labelX: LEFT + index * slot + slot * 0.5,
      labelY: bottom + 18,
      pointX: LEFT + index * slot + slot * 0.5,
      pointY: bottom - span * cumulative,
      cumulative,
    }
  })
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((ratio) => ({
    y: bottom - span * ratio,
    count: Math.round(peak * ratio),
    percent: Math.round(ratio * 100),
  }))
  return { bottom, span, peak, bars, ticks }
})

const guide = computed(() => {
  const { bottom, span } = geometry.value
  return bottom - span * 0.8
})
</script>

<template>
  <div v-if="!rows.length" class="empty">还没有缺陷，画不出帕累托图。</div>
  <div v-else class="chart">
    <svg
      :viewBox="`0 0 ${width} ${height}`"
      preserveAspectRatio="xMinYMin meet"
      role="img"
      aria-label="缺陷类别帕累托图"
    >
      <rect :width="width" :height="height" fill="#FFFFFF" />

      <g>
        <text :x="LEFT" y="14" font-size="11" fill="#51647C">
          柱：缺陷数　线：累计占比
        </text>
      </g>

      <g v-for="(tick, index) in geometry.ticks" :key="`tick-${index}`">
        <line :x1="LEFT" :y1="tick.y" :x2="width - RIGHT" :y2="tick.y" stroke="#E4EAF0" />
        <text :x="LEFT - 8" :y="tick.y + 4" font-size="11" fill="#51647C" text-anchor="end">
          {{ tick.count }}
        </text>
        <text :x="width - RIGHT + 8" :y="tick.y + 4" font-size="11" fill="#BF5204">
          {{ tick.percent }}%
        </text>
      </g>

      <line
        :x1="LEFT"
        :y1="guide"
        :x2="width - RIGHT"
        :y2="guide"
        stroke="#BF5204"
        stroke-dasharray="4 4"
        opacity="0.45"
      />
      <text :x="LEFT + 4" :y="guide - 4" font-size="10.5" fill="#BF5204">80% 累计线</text>

      <g v-for="(bar, index) in geometry.bars" :key="`bar-${index}`">
        <rect :x="bar.x" :y="bar.y" :width="bar.w" :height="bar.h" fill="#1D62DD" rx="2">
          <title>{{ bar.name }}：{{ bar.count }} 处（{{ pct(bar.share, 1) }}）</title>
        </rect>
        <text :x="bar.labelX" :y="bar.labelY" font-size="11" fill="#18222E" text-anchor="middle">
          {{ bar.name }}
        </text>
      </g>

      <polyline
        :points="geometry.bars.map((bar) => `${bar.pointX},${bar.pointY}`).join(' ')"
        fill="none"
        stroke="#BF5204"
        stroke-width="2"
      />

      <g v-for="(bar, index) in geometry.bars" :key="`point-${index}`">
        <circle :cx="bar.pointX" :cy="bar.pointY" r="3" fill="#BF5204">
          <title>{{ bar.name }} 累计 {{ pct(bar.cumulative, 1) }}</title>
        </circle>
        <text
          :x="bar.pointX"
          :y="bar.pointY - 8"
          font-size="10.5"
          fill="#BF5204"
          text-anchor="middle"
        >
          {{ pct(bar.cumulative, 0) }}
        </text>
      </g>

      <line
        :x1="LEFT"
        :y1="geometry.bottom"
        :x2="width - RIGHT"
        :y2="geometry.bottom"
        stroke="#91A1B2"
      />
      <text :x="LEFT" :y="height - 12" font-size="11" fill="#51647C">
        前两类缺陷通常就占了大头，改进先从这里下手。
      </text>
    </svg>
  </div>
</template>
