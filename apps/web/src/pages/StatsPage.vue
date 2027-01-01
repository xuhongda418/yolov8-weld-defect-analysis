<script setup lang="ts">
/**
 * 统计页：按天/周看缺陷率趋势，再看缺陷类别、等级、区段分布。
 * 三个接口分别取数，哪个挂了就只提示哪一个，其余照常显示。
 */
import { computed, onMounted, ref } from 'vue'
import {
  describeError,
  downloadCsv,
  quality,
  sections,
  stats,
  type QualityResponse,
  type SectionsResponse,
  type StatsResponse,
} from '../api/client'
import HeatMap from '../components/HeatMap.vue'
import ParetoChart from '../components/ParetoChart.vue'
import StatCard from '../components/StatCard.vue'
import TrendChart from '../components/TrendChart.vue'
import { amount, num, pct } from '../utils/format'

interface Problem {
  title: string
  message: string
  hint: string
}

const filters = ref({ granularity: 'day' as 'day' | 'week', batch: '', station: '' })
const statsData = ref<StatsResponse | null>(null)
const sectionsData = ref<SectionsResponse | null>(null)
const qualityData = ref<QualityResponse | null>(null)
const loading = ref(false)
const problems = ref<Problem[]>([])
const exporting = ref(false)
const exportMessage = ref('')
const exportError = ref<{ message: string; hint: string } | null>(null)

function query() {
  return { batch: filters.value.batch.trim(), station: filters.value.station.trim() }
}

async function load(): Promise<void> {
  loading.value = true
  problems.value = []
  const base = query()
  const [trend, section, qualityResult] = await Promise.allSettled([
    stats({ ...base, granularity: filters.value.granularity }),
    sections(base),
    quality(base),
  ])

  if (trend.status === 'fulfilled') {
    statsData.value = trend.value
  } else {
    statsData.value = null
    problems.value.push({ title: '趋势与类别统计', ...describeError(trend.reason) })
  }

  if (section.status === 'fulfilled') {
    sectionsData.value = section.value
  } else {
    sectionsData.value = null
    problems.value.push({ title: '区段统计', ...describeError(section.reason) })
  }

  if (qualityResult.status === 'fulfilled') {
    qualityData.value = qualityResult.value
  } else {
    qualityData.value = null
    problems.value.push({ title: '质量总览', ...describeError(qualityResult.reason) })
  }

  loading.value = false
}

function switchGranularity(value: 'day' | 'week'): void {
  if (filters.value.granularity === value) return
  filters.value.granularity = value
  void load()
}

interface Bar {
  label: string
  value: number
  width: number
  text: string
  tone: string
}

function toBars(rows: { label: string; value: number; text: string; tone?: string }[]): Bar[] {
  const max = Math.max(1, ...rows.map((row) => row.value))
  return rows.map((row) => ({
    label: row.label,
    value: row.value,
    width: (row.value / max) * 100,
    text: row.text,
    tone: row.tone || '',
  }))
}

const classBars = computed<Bar[]>(() =>
  toBars(
    (statsData.value?.by_class ?? []).map((row) => ({
      label: row.name || row.cls,
      value: Number(row.count) || 0,
      text: `${num(row.count)} 处`,
    })),
  ),
)

const gradeTones = ['ok', 'mild', 'warn', 'bad']

const gradeBars = computed<Bar[]>(() =>
  toBars(
    (statsData.value?.grades ?? []).map((row, index) => ({
      label: `${row.name || '—'} ${row.text || ''}`.trim(),
      value: Number(row.welds) || 0,
      text: `${num(row.welds)} 条 · ${pct(row.share, 1)}`,
      tone: gradeTones[index] || '',
    })),
  ),
)

const sideBars = computed<Bar[]>(() => {
  const sides = sectionsData.value?.sides
  return toBars([
    { label: '左侧', value: Number(sides?.left) || 0, text: `${num(sides?.left)} 处` },
    { label: '中部', value: Number(sides?.middle) || 0, text: `${num(sides?.middle)} 处` },
    { label: '右侧', value: Number(sides?.right) || 0, text: `${num(sides?.right)} 处` },
  ])
})

const hotSpots = computed(() => sectionsData.value?.hot ?? [])
const heat = computed(() => sectionsData.value?.heat ?? { rows: [], cols: [], values: [] })

const hasAnyData = computed(
  () => Boolean(statsData.value?.points.length || statsData.value?.by_class.length || qualityData.value?.welds),
)

async function exportSections(): Promise<void> {
  exporting.value = true
  exportMessage.value = ''
  exportError.value = null
  try {
    const name = await downloadCsv('sections', query())
    exportMessage.value = `已导出 ${name}（区段统计，按当前条件）。`
  } catch (cause) {
    exportError.value = describeError(cause)
  } finally {
    exporting.value = false
  }
}

onMounted(load)
</script>

<template>
  <section class="page">
    <header class="page-head">
      <h2>统计分析</h2>
      <p class="lead">
        一条焊缝看不出规律，一批放一起问题就出来了：缺陷率是升是降、哪一类最多、哪一段总出事、偏左还是偏右。
      </p>
    </header>

    <div class="card">
      <div class="form-grid">
        <div class="field">
          <label>批次</label>
          <input v-model="filters.batch" type="text" placeholder="全部批次" @keydown.enter="load" />
        </div>
        <div class="field">
          <label>工位</label>
          <input v-model="filters.station" type="text" placeholder="全部工位" @keydown.enter="load" />
        </div>
        <div class="field">
          <label>趋势粒度</label>
          <div class="row">
            <button
              class="btn small"
              :class="{ primary: filters.granularity === 'day' }"
              :disabled="loading"
              @click="switchGranularity('day')"
            >
              按天
            </button>
            <button
              class="btn small"
              :class="{ primary: filters.granularity === 'week' }"
              :disabled="loading"
              @click="switchGranularity('week')"
            >
              按周
            </button>
          </div>
        </div>
      </div>
      <div class="actions">
        <button class="btn primary" :disabled="loading" @click="load">
          {{ loading ? '统计中…' : '刷新统计' }}
        </button>
        <button class="btn" :disabled="exporting" @click="exportSections">
          {{ exporting ? '导出中…' : '导出 sections.csv' }}
        </button>
        <span v-if="loading" class="card-note">正在取趋势、区段与质量三组数据…</span>
      </div>

      <div v-for="item in problems" :key="item.title" class="notice error" style="margin-top: 12px">
        <strong>{{ item.title }}取数失败：{{ item.message }}</strong>
        <span class="hint">怎么办：{{ item.hint }}</span>
      </div>

      <div v-if="exportMessage" class="notice ok" style="margin-top: 12px">
        <strong>{{ exportMessage }}</strong>
        <span class="hint">每一行是一个区段，含缺陷数、密度与面积，可直接放进报告。</span>
      </div>
      <div v-if="exportError" class="notice error" style="margin-top: 12px">
        <strong>导出失败：{{ exportError.message }}</strong>
        <span class="hint">怎么办：{{ exportError.hint }}</span>
      </div>
    </div>

    <div class="stat-grid">
      <StatCard label="焊缝总数" :value="num(qualityData?.welds)" hint="符合当前筛选条件" />
      <StatCard
        label="不合格焊缝"
        :value="num(qualityData?.defective)"
        :hint="`缺陷率 ${pct(qualityData?.defect_rate, 1)}`"
        tone="warn"
      />
      <StatCard label="缺陷总数" :value="num(qualityData?.defects)" hint="全部类别合计" />
      <StatCard
        label="缺陷面积占比"
        :value="pct(qualityData?.areas?.ratio, 2)"
        :hint="`缺陷 ${amount(qualityData?.areas?.defect_mm2)} / 焊缝 ${amount(qualityData?.areas?.weld_mm2)} mm²`"
      />
      <StatCard
        label="焊缝总长"
        :value="`${num(sectionsData?.total?.length_m, 2)} m`"
        :hint="`共 ${num(sectionsData?.total?.welds)} 条焊缝`"
      />
    </div>

    <div class="card">
      <div class="card-head">
        <h3>缺陷率趋势（{{ filters.granularity === 'day' ? '按天' : '按周' }}）</h3>
        <span class="card-note">分母是该时段检测的焊缝条数</span>
      </div>
      <div v-if="loading" class="loading">正在计算趋势…</div>
      <TrendChart v-else-if="statsData" :points="statsData.points" />
      <div v-else class="empty">趋势数据没取到，看上面红色的提示。</div>
    </div>

    <div class="grid two">
      <div class="card">
        <div class="card-head"><h3>缺陷类别分布</h3><span class="card-note">按检出数量</span></div>
        <div v-if="classBars.length" class="bars">
          <div v-for="item in classBars" :key="item.label" class="bar-row">
            <span class="bar-label">{{ item.label }}</span>
            <span class="bar-track"><span class="bar-fill" :style="{ width: `${item.width}%` }"></span></span>
            <span class="bar-value">{{ item.text }}</span>
          </div>
        </div>
        <div v-else class="empty">这段时间没有检出缺陷，类别分布是空的。</div>
      </div>

      <div class="card">
        <div class="card-head"><h3>等级分布</h3><span class="card-note">A 合格 · B 轻微 · C 较重 · D 严重</span></div>
        <div v-if="gradeBars.length" class="bars">
          <div v-for="item in gradeBars" :key="item.label" class="bar-row">
            <span class="bar-label">{{ item.label }}</span>
            <span class="bar-track">
              <span class="bar-fill" :class="item.tone" :style="{ width: `${item.width}%` }"></span>
            </span>
            <span class="bar-value">{{ item.text }}</span>
          </div>
        </div>
        <div v-else class="empty">还没有等级数据。</div>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <h3>缺陷类别帕累托图</h3>
        <span class="card-note">柱子是数量，折线是累计占比；累计到 80% 的那几类就是主要矛盾</span>
      </div>
      <ParetoChart :rows="statsData?.pareto ?? []" />
    </div>

    <div class="card">
      <div class="card-head">
        <h3>区段热力图</h3>
        <span class="card-note">行是批次，列是区段（第 1 段 → 第 N 段），颜色越深缺陷越多</span>
      </div>
      <HeatMap :rows="heat.rows" :cols="heat.cols" :values="heat.values" />
    </div>

    <div class="grid two">
      <div class="card">
        <div class="card-head">
          <h3>高发区段</h3>
          <span class="card-note">超过“平均 + 一个标准差”的区段</span>
        </div>
        <div v-if="hotSpots.length" class="bars">
          <div v-for="item in hotSpots" :key="item.index" class="notice warn">
            <strong>第 {{ item.index }} 段 · {{ item.count }} 处</strong>
            <span class="hint">{{ item.reason }}</span>
          </div>
        </div>
        <div v-else class="empty">各区段分布很均匀，没有特别冒尖的区段。</div>
      </div>

      <div class="card">
        <div class="card-head">
          <h3>左中右分布</h3>
          <span class="card-note">偏左或偏右往往说明对中或夹具有问题</span>
        </div>
        <div v-if="sectionsData" class="bars">
          <div v-for="item in sideBars" :key="item.label" class="bar-row">
            <span class="bar-label">{{ item.label }}</span>
            <span class="bar-track">
              <span class="bar-fill ok" :style="{ width: `${item.width}%` }"></span>
            </span>
            <span class="bar-value">{{ item.text }}</span>
          </div>
        </div>
        <div v-else class="empty">左中右数据没取到。</div>
      </div>
    </div>

    <div v-if="!loading && !hasAnyData" class="card empty">
      这些条件下还没有任何数据。先去“检测”或“批量”页跑几条焊缝，或者把批次清空再看看。
    </div>
  </section>
</template>
