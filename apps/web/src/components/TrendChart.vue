<script setup lang="ts">
/** 缺陷率趋势折线（SVG 手绘）。横轴按天或按周，纵轴是缺陷率。 */
import { computed } from 'vue'
import type { StatsPoint } from '../api/client'
import { pct, periodText } from '../utils/format'

const props = withDefaults(
  defineProps<{
    points: StatsPoint[]
    width?: number
    height?: number
  }>(),
  { width: 720, height: 280 },
)

const LEFT = 52
const RIGHT = 20
const TOP = 26

const geometry = computed(() => {
  const bottom = props.height - 48
  const span = bottom - TOP
  const plotWidth = props.width - LEFT - RIGHT
  const total = props.points.length
  const peak = Math.max(0.05, ...props.points.map((point) => Number(point.defect_rate) || 0))
  const maxRate = Math.min(1, peak * 1.2)
  const step = total > 1 ? plotWidth / (total - 1) : 0

  const dots = props.points.map((point, index) => {
    const rate = Math.min(1, Math.max(0, Number(point.defect_rate) || 0))
    const x = total > 1 ? LEFT + index * step : LEFT + plotWidth / 2
    const y = bottom - (rate / maxRate) * span
    return {
      x,
      y,
      rate,
      label: periodText(point.period),
      period: point.period,
      records: point.records,
      defective: point.defective,
      showLabel: index % Math.max(1, Math.ceil(total / 9)) === 0 || index === total - 1,
    }
  })

  const ticks = [0, 0.25, 0.5, 0.75, 1].map((ratio) => ({
    y: bottom - span * ratio,
    text: pct(maxRate * ratio, 1),
  }))

  return { bottom, span, maxRate, dots, ticks }
})
</script>

<template>
  <div v-if="!points.length" class="empty">
    这段时间还没有检测记录，趋势图画不出来。放宽日期或换批次再看看。
  </div>
  <div v-else class="chart">
    <svg
      :viewBox="`0 0 ${width} ${height}`"
      preserveAspectRatio="xMinYMin meet"
      role="img"
      aria-label="缺陷率趋势"
    >
      <rect :width="width" :height="height" fill="#FFFFFF" />

      <g v-for="(tick, index) in geometry.ticks" :key="`tick-${index}`">
        <line :x1="LEFT" :y1="tick.y" :x2="width - RIGHT" :y2="tick.y" stroke="#E4EAF0" />
        <text :x="LEFT - 8" :y="tick.y + 4" font-size="11" fill="#51647C" text-anchor="end">
          {{ tick.text }}
        </text>
      </g>

      <polygon
        :points="[
          `${geometry.dots[0].x},${geometry.bottom}`,
          ...geometry.dots.map((dot) => `${dot.x},${dot.y}`),
          `${geometry.dots[geometry.dots.length - 1].x},${geometry.bottom}`,
        ].join(' ')"
        fill="#1D62DD"
        opacity="0.08"
      />

      <polyline
        :points="geometry.dots.map((dot) => `${dot.x},${dot.y}`).join(' ')"
        fill="none"
        stroke="#1D62DD"
        stroke-width="2"
      />

      <g v-for="(dot, index) in geometry.dots" :key="`dot-${index}`">
        <circle :cx="dot.x" :cy="dot.y" r="3.5" fill="#FFFFFF" stroke="#1D62DD" stroke-width="2">
          <title>{{ dot.period }}：缺陷率 {{ pct(dot.rate, 1) }}，记录 {{ dot.records }} 条，不合格 {{ dot.defective }} 条</title>
        </circle>
        <text
          v-if="dot.showLabel"
          :x="dot.x"
          :y="geometry.bottom + 18"
          font-size="11"
          fill="#51647C"
          text-anchor="middle"
        >
          {{ dot.label }}
        </text>
      </g>

      <line
        :x1="LEFT"
        :y1="geometry.bottom"
        :x2="width - RIGHT"
        :y2="geometry.bottom"
        stroke="#91A1B2"
      />
      <text :x="LEFT" :y="height - 10" font-size="11" fill="#51647C">
        纵轴上限 {{ pct(geometry.maxRate, 1) }}，鼠标停在点上可以看到该时段的记录数与不合格数。
      </text>
    </svg>
  </div>
</template>
