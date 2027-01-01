<script setup lang="ts">
/** 单条焊缝的完整结果：左原图、右画框图，加缺陷清单与区段统计。历史页和追溯页共用。 */
import { computed, ref, watch } from 'vue'
import { imageUrl, type WeldRecord } from '../api/client'
import { amount, gradeTone, num, pct, sideText, thresholdText, timeText } from '../utils/format'

const props = withDefaults(
  defineProps<{
    record: WeldRecord | null
    loading?: boolean
    emptyText?: string
  }>(),
  { loading: false, emptyText: '还没有选中记录' },
)

const originalFailed = ref(false)
const renderedFailed = ref(false)

watch(
  () => props.record?.id,
  () => {
    originalFailed.value = false
    renderedFailed.value = false
  },
)

const originalSrc = computed(() => {
  const record = props.record
  if (!record) return ''
  return record.images?.original || imageUrl(record.id, 'original')
})

const renderedSrc = computed(() => {
  const record = props.record
  if (!record) return ''
  return record.images?.rendered || imageUrl(record.id, 'rendered')
})

const defects = computed(() => props.record?.detections ?? [])

const sections = computed(() => props.record?.sections ?? [])

/** 区段数量最多的一段，用来在表里标出高发段。 */
const peakSection = computed(() => {
  let best = 0
  for (const row of sections.value) best = Math.max(best, Number(row.count) || 0)
  return best
})
</script>

<template>
  <div v-if="loading" class="card loading">正在读取这条焊缝的详情…</div>
  <div v-else-if="!record" class="card empty">{{ emptyText }}</div>
  <div v-else class="card detail">
    <div class="card-head">
      <h3>
        焊缝 {{ record.weld_no || record.id }}
        <span class="badge" :class="gradeTone(record.grade?.name)">
          {{ record.grade?.name || '—' }} {{ record.grade?.text || '' }}
        </span>
        <span class="badge" :class="record.is_defect ? 'warn' : 'ok'">
          {{ record.is_defect ? '判为不合格' : '判为合格' }}
        </span>
      </h3>
      <span class="card-note">{{ timeText(record.created_at) }}</span>
    </div>

    <dl class="kv">
      <dt>记录编号</dt>
      <dd class="mono">{{ record.id }}</dd>
      <dt>批次 / 工位</dt>
      <dd>{{ record.batch || '—' }} / {{ record.station || '—' }}</dd>
      <dt>模型</dt>
      <dd>{{ record.model_name || '—' }} <span class="mono muted">（{{ record.model_ref || '—' }}）</span></dd>
      <dt>阈值</dt>
      <dd>{{ thresholdText(record.thresholds) }}</dd>
      <dt>图片尺寸</dt>
      <dd>{{ num(record.width) }} × {{ num(record.height) }} px</dd>
      <dt>缺陷 / 面积</dt>
      <dd>
        {{ num(record.defect_count) }} 处 · 占焊缝 {{ pct(record.area_ratio, 2) }}
      </dd>
      <dt>ROI</dt>
      <dd class="mono">
        x {{ num(record.roi?.x) }} · y {{ num(record.roi?.y) }} · w {{ num(record.roi?.width) }} · h
        {{ num(record.roi?.height) }}（{{ record.roi?.source || '—' }}）
      </dd>
      <dt>左右分布</dt>
      <dd>
        左 {{ num(record.sides?.left) }} / 中 {{ num(record.sides?.middle) }} / 右
        {{ num(record.sides?.right) }}
      </dd>
    </dl>

    <div class="grid two" style="margin-top: 14px">
      <div>
        <div class="shot">
          <img v-if="!originalFailed" :src="originalSrc" alt="焊缝原图" @error="originalFailed = true" />
          <span v-else class="muted">原图加载失败：图像文件可能已被清理，记录本身还在。</span>
        </div>
        <div class="shot-cap"><span>原图</span><span class="mono">{{ record.id }}</span></div>
      </div>
      <div>
        <div class="shot">
          <img
            v-if="!renderedFailed"
            :src="renderedSrc"
            alt="画好检测框的图"
            @error="renderedFailed = true"
          />
          <span v-else class="muted">结果图加载失败：稍后刷新，或到后端日志里看生成这一步有没有报错。</span>
        </div>
        <div class="shot-cap"><span>检测结果（框 + 区段）</span><span class="mono">model {{ record.model_ref || '—' }}</span></div>
      </div>
    </div>

    <h4 style="margin: 18px 0 8px">缺陷清单（{{ defects.length }} 处）</h4>
    <div v-if="!defects.length" class="empty">这条焊缝没有检出缺陷，等级为 {{ record.grade?.name || 'A' }}。</div>
    <div v-else class="table-wrap">
      <table class="table">
        <thead>
          <tr>
            <th>#</th>
            <th>类别</th>
            <th>置信度</th>
            <th>第几段</th>
            <th>横向位置</th>
            <th>距起点</th>
            <th>面积 mm²</th>
            <th>框</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="(item, index) in defects" :key="index">
            <td>{{ index + 1 }}</td>
            <td>{{ item.cls }}</td>
            <td>{{ pct(item.conf, 1) }}</td>
            <td>第 {{ item.position?.section ?? '—' }} 段</td>
            <td>{{ item.position?.side_text || sideText(item.position?.side || '') }}</td>
            <td>{{ amount(item.position?.length_mm) }} mm</td>
            <td>{{ amount(item.area_mm2) }}</td>
            <td class="mono">[{{ (item.box || []).map((v) => Math.round(v)).join(', ') }}]</td>
          </tr>
        </tbody>
      </table>
    </div>

    <h4 style="margin: 18px 0 8px">区段统计</h4>
    <div v-if="!sections.length" class="empty">没有区段数据。</div>
    <div v-else class="bars">
      <div v-for="row in sections" :key="row.index" class="bar-row">
        <span class="bar-label">第 {{ row.index }} 段</span>
        <span class="bar-track">
          <span
            class="bar-fill"
            :class="{ bad: peakSection > 0 && row.count === peakSection, ok: row.count === 0 }"
            :style="{ width: `${peakSection ? (row.count / peakSection) * 100 : 0}%` }"
          ></span>
        </span>
        <span class="bar-value">{{ row.count }} 处 · {{ amount(row.density) }}/m</span>
      </div>
    </div>
  </div>
</template>
