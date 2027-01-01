<script setup lang="ts">
/**
 * 区段热力图（纯 SVG，不引图表库）。
 * 一行是一个批次（或类别），一列是一个区段，颜色越深缺陷越多。
 */
import { computed } from 'vue'

const props = withDefaults(
  defineProps<{
    rows: string[]
    cols: (string | number)[]
    values: number[][]
    max?: number
    cell?: number
    labelWidth?: number
    caption?: string
  }>(),
  {
    max: 0,
    cell: 34,
    labelWidth: 96,
    caption: '区段（沿焊缝长度方向）',
  },
)

const LOW: [number, number, number] = [238, 242, 245]
const HIGH: [number, number, number] = [198, 58, 94]

function mix(ratio: number): string {
  const t = Math.min(1, Math.max(0, ratio))
  const channels = LOW.map((low, index) => Math.round(low + (HIGH[index] - low) * t))
  return `rgb(${channels.join(',')})`
}

const peak = computed(() => {
  if (props.max && props.max > 0) return props.max
  let best = 0
  for (const row of props.values) {
    for (const value of row) best = Math.max(best, Number(value) || 0)
  }
  return Math.max(1, best)
})

const top = 28

const width = computed(() => props.labelWidth + props.cols.length * props.cell + 16)

const height = computed(() => top + Math.max(1, props.rows.length) * props.cell + 42)

const empty = computed(() => !props.rows.length || !props.cols.length)

interface Cell {
  x: number
  y: number
  size: number
  fill: string
  ink: string
  value: number
  tip: string
}

interface Row {
  name: string
  y: number
  cells: Cell[]
}

const grid = computed<Row[]>(() =>
  props.rows.map((name, rowIndex) => {
    const y = top + rowIndex * props.cell
    const cells = props.cols.map((col, colIndex) => {
      const value = Number(props.values[rowIndex]?.[colIndex] ?? 0) || 0
      const ratio = value / peak.value
      return {
        x: props.labelWidth + colIndex * props.cell,
        y,
        size: props.cell,
        fill: mix(ratio),
        ink: ratio > 0.55 ? '#FFFFFF' : '#18222E',
        value,
        tip: `${name} · 第 ${col} 段：${value} 处`,
      }
    })
    return { name, y, cells }
  }),
)

const legend = computed(() =>
  [0, 0.25, 0.5, 0.75, 1].map((ratio, index) => ({
    x: props.labelWidth + index * 22,
    fill: mix(ratio),
  })),
)

const legendY = computed(() => top + Math.max(1, props.rows.length) * props.cell + 6)
</script>

<template>
  <div v-if="empty" class="empty">还没有区段数据。换一个批次或工位再试试。</div>
  <div v-else class="chart">
    <svg :viewBox="`0 0 ${width} ${height}`" preserveAspectRatio="xMinYMin meet" role="img">
      <rect :width="width" :height="height" fill="#FFFFFF" />

      <text
        v-for="(col, index) in cols"
        :key="`col-${index}`"
        :x="labelWidth + index * cell + cell / 2"
        :y="18"
        font-size="11"
        fill="#51647C"
        text-anchor="middle"
      >
        {{ col }}
      </text>

      <g v-for="row in grid" :key="row.name">
        <text
          :x="labelWidth - 8"
          :y="row.y + cell * 0.62"
          font-size="12"
          fill="#18222E"
          text-anchor="end"
        >
          {{ row.name }}
        </text>
        <rect
          v-for="(item, index) in row.cells"
          :key="`cell-${index}`"
          :x="item.x + 1"
          :y="item.y + 1"
          :width="item.size - 2"
          :height="item.size - 2"
          rx="3"
          :fill="item.fill"
        >
          <title>{{ item.tip }}</title>
        </rect>
        <text
          v-for="(item, index) in row.cells"
          v-show="item.value"
          :key="`num-${index}`"
          :x="item.x + item.size / 2"
          :y="item.y + item.size * 0.65"
          font-size="12"
          :fill="item.ink"
          text-anchor="middle"
        >
          {{ item.value }}
        </text>
      </g>

      <text :x="labelWidth" :y="height - 10" font-size="11" fill="#51647C">{{ caption }}</text>
      <g>
        <text :x="labelWidth - 8" :y="legendY + 9" font-size="11" fill="#51647C" text-anchor="end">
          少
        </text>
        <rect
          v-for="(item, index) in legend"
          :key="`legend-${index}`"
          :x="item.x"
          :y="legendY"
          width="22"
          height="9"
          :fill="item.fill"
        />
        <text :x="labelWidth + 5 * 22 + 6" :y="legendY + 9" font-size="11" fill="#51647C">
          多（最多 {{ peak }} 处）
        </text>
      </g>
    </svg>
  </div>
</template>
