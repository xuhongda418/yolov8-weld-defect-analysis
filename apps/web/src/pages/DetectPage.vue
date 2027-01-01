<script setup lang="ts">
/**
 * 检测页：一张焊缝图 → 缺陷清单 + 等级 + 缺陷在焊缝长度方向上的落点。
 * 结果用后端返回的图片地址，不再本地重画框，避免前后端两套画法对不上。
 */
import { computed, ref } from 'vue'
import { describeError, detect, imageUrl, type WeldRecord } from '../api/client'
import UploadBox from '../components/UploadBox.vue'
import StatCard from '../components/StatCard.vue'
import {
  amount,
  CLASS_TEXT,
  clsText,
  gradeTone,
  num,
  pct,
  sideText,
  thresholdText,
  timeText,
} from '../utils/format'

const CLASS_COLOR: Record<string, string> = {
  porosity: '#1D62DD',
  crack: '#C63A5E',
  spatter: '#BF5204',
}

function classColor(cls: string): string {
  return CLASS_COLOR[cls] || '#1F8A5B'
}

const form = ref({ batch: '', station: '', weldNo: '' })
const file = ref<File | null>(null)
const loading = ref(false)
const error = ref<{ message: string; hint: string } | null>(null)
const record = ref<WeldRecord | null>(null)
const upload = ref<InstanceType<typeof UploadBox> | null>(null)

function onPick(files: File[]): void {
  file.value = files[0] ?? null
  error.value = null
}

async function submit(): Promise<void> {
  const picked = file.value
  if (!picked) {
    error.value = {
      message: '还没选图片',
      hint: '把焊缝照片拖进上面的虚线框，或点一下框选择文件，然后再点“开始检测”。',
    }
    return
  }
  loading.value = true
  error.value = null
  record.value = null
  try {
    record.value = await detect(picked, {
      batch: form.value.batch.trim(),
      station: form.value.station.trim(),
      weldNo: form.value.weldNo.trim(),
    })
  } catch (cause) {
    error.value = describeError(cause)
  } finally {
    loading.value = false
  }
}

function reset(): void {
  file.value = null
  record.value = null
  error.value = null
  upload.value?.clear()
}

/** 图片地址优先用后端返回的，缺了再按记录编号拼。 */
const originalSrc = computed(() => {
  const row = record.value
  return row ? row.images?.original || imageUrl(row.id, 'original') : ''
})

const renderedSrc = computed(() => {
  const row = record.value
  return row ? row.images?.rendered || imageUrl(row.id, 'rendered') : ''
})

const classCounts = computed(() => {
  const counts = record.value?.class_counts
  if (!counts) return []
  return Object.entries(counts)
    .filter(([key]) => key !== 'total')
    .map(([cls, value]) => ({ cls, name: clsText(cls), count: Number(value) || 0 }))
})

/** 图例：分布条上的点用什么颜色，这里就写什么颜色。 */
const legend = computed(() =>
  Object.entries(CLASS_TEXT).map(([cls, name]) => ({ cls, name, color: classColor(cls) })),
)

/** 展开分布条：一条横轴代表整条焊缝，缺陷按位置 t 落点，纵向按左中右铺开。 */
const strip = computed(() => {
  const row = record.value
  if (!row) return null
  const width = 780
  const height = 172
  const left = 60
  const right = 26
  const top = 30
  const bottom = height - 44
  const count = Math.max(2, row.sections?.length || 10)
  const clamp = (value: number) => Math.min(1, Math.max(0, Number.isFinite(value) ? value : 0))
  const xOf = (t: number) => left + clamp(t) * (width - left - right)
  const yOf = (lateral: number) => top + clamp(lateral) * (bottom - top)
  const dividers = Array.from({ length: count }, (_, index) => ({
    index: index + 1,
    x: xOf((index + 1) / count),
    labelX: left + ((index + 0.5) / count) * (width - left - right),
  }))
  const marks = (row.detections || []).map((item) => ({
    x: xOf(item.position?.t ?? 0),
    y: yOf(item.position?.lateral ?? 0.5),
    color: classColor(item.cls),
    tip: `${clsText(item.cls)} 置信度 ${pct(item.conf, 1)} · 第 ${item.position?.section ?? '—'} 段 · ${
      item.position?.side_text || sideText(item.position?.side || '')
    } · 距起点 ${amount(item.position?.length_mm)} mm`,
  }))
  return { width, height, left, right, top, bottom, count, dividers, marks, axisWidth: width - left - right }
})
</script>

<template>
  <section class="page">
    <header class="page-head">
      <h2>焊缝缺陷检测</h2>
      <p class="lead">
        上传一张焊缝表面照片，系统找出气孔、裂纹、飞溅，给出这条焊缝的等级，并标出每个缺陷落在焊缝的第几段、偏左还是偏右。
      </p>
    </header>

    <div class="card">
      <div class="form-grid">
        <div class="field">
          <label>批次（可不填）</label>
          <input v-model="form.batch" type="text" placeholder="例如 B2401" />
        </div>
        <div class="field">
          <label>工位（可不填）</label>
          <input v-model="form.station" type="text" placeholder="例如 工位-01" />
        </div>
        <div class="field">
          <label>焊缝编号（可不填）</label>
          <input v-model="form.weldNo" type="text" placeholder="例如 W-0007" />
        </div>
      </div>

      <UploadBox
        ref="upload"
        accept="image/*"
        hint="支持 jpg / png / bmp，一次一张；批量请到“批量”页"
        :disabled="loading"
        @change="onPick"
      />

      <div class="actions">
        <button class="btn primary" :disabled="loading || !file" @click="submit">
          {{ loading ? '正在检测…' : '开始检测' }}
        </button>
        <button class="btn" :disabled="loading" @click="reset">清空</button>
        <span class="card-note">不填批次工位也能检测，只是之后按批次统计时会归到“未标注”。</span>
      </div>

      <div v-if="error" class="notice error" style="margin-top: 12px">
        <strong>检测没成功：{{ error.message }}</strong>
        <span class="hint">怎么办：{{ error.hint }}</span>
      </div>
    </div>

    <div v-if="loading" class="card loading">图片正在上传并推理，一张图通常几秒，请不要关页面…</div>

    <template v-else-if="record">
      <div class="stat-grid">
        <StatCard label="缺陷总数" :value="num(record.defect_count)" hint="这条焊缝检出几处" :tone="record.is_defect ? 'warn' : 'ok'" />
        <StatCard label="等级" :value="record.grade?.name || '—'" :hint="record.grade?.text || ''" :tone="gradeTone(record.grade?.name)" />
        <StatCard label="缺陷面积占比" :value="pct(record.area_ratio, 2)" hint="缺陷面积 ÷ 焊缝面积" />
        <StatCard
          label="检测模型"
          :value="record.model_name || record.model_ref || '—'"
          :hint="thresholdText(record.thresholds)"
        />
      </div>

      <div class="grid two">
        <div class="card">
          <div class="card-head"><h3>原图</h3><span class="card-note">{{ timeText(record.created_at) }}</span></div>
          <div class="shot"><img :src="originalSrc" alt="焊缝原图" /></div>
        </div>
        <div class="card">
          <div class="card-head">
            <h3>检测结果</h3>
            <span class="card-note">模型 {{ record.model_name || record.model_ref }} · 阈值 {{ thresholdText(record.thresholds) }}</span>
          </div>
          <div class="shot"><img :src="renderedSrc" alt="带检测框的结果图" /></div>
        </div>
      </div>

      <div class="card">
        <div class="card-head">
          <h3>缺陷清单（{{ record.defect_count }} 处）</h3>
          <span class="tag-list">
            <span v-for="item in classCounts" :key="item.cls" class="badge">
              {{ item.name }} {{ item.count }}
            </span>
          </span>
        </div>
        <div v-if="!record.detections?.length" class="empty">
          这条焊缝没有检出缺陷，等级 {{ record.grade?.name || 'A' }}（{{ record.grade?.text || '合格' }}）。
        </div>
        <div v-else class="table-wrap">
          <table class="table">
            <thead>
              <tr>
                <th>#</th>
                <th>类别</th>
                <th>置信度</th>
                <th>第几段</th>
                <th>左右</th>
                <th>距起点</th>
                <th>面积 mm²</th>
                <th>位置 t</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="(item, index) in record.detections" :key="index">
                <td>{{ index + 1 }}</td>
                <td>{{ clsText(item.cls) }}</td>
                <td>{{ pct(item.conf, 1) }}</td>
                <td>第 {{ item.position?.section ?? '—' }} 段</td>
                <td>{{ item.position?.side_text || sideText(item.position?.side || '') }}</td>
                <td>{{ amount(item.position?.length_mm) }} mm</td>
                <td>{{ amount(item.area_mm2) }}</td>
                <td>{{ num(item.position?.t ?? 0, 3) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      <div v-if="strip" class="card">
        <div class="card-head">
          <h3>展开分布条</h3>
          <span class="card-note">横轴是整条焊缝（左端起点、右端终点），纵向按左 / 中 / 右铺开</span>
        </div>
        <div class="strip">
          <svg :viewBox="`0 0 ${strip.width} ${strip.height}`" preserveAspectRatio="xMinYMin meet" role="img" aria-label="缺陷沿焊缝的展开分布">
            <rect :width="strip.width" :height="strip.height" fill="#FFFFFF" />
            <rect
              :x="strip.left"
              :y="strip.top"
              :width="strip.axisWidth"
              :height="strip.bottom - strip.top"
              fill="#F7FAFD"
              stroke="#E4EAF0"
            />

            <line
              v-for="item in strip.dividers"
              :key="`divider-${item.index}`"
              :x1="item.x"
              :y1="strip.top"
              :x2="item.x"
              :y2="strip.bottom"
              stroke="#E4EAF0"
              stroke-dasharray="3 3"
            />
            <text
              v-for="item in strip.dividers"
              :key="`label-${item.index}`"
              :x="item.labelX"
              :y="strip.bottom + 16"
              font-size="10.5"
              fill="#51647C"
              text-anchor="middle"
            >
              {{ item.index }}
            </text>

            <text :x="strip.left - 8" :y="strip.top + 10" font-size="11" fill="#51647C" text-anchor="end">左</text>
            <text :x="strip.left - 8" :y="(strip.top + strip.bottom) / 2 + 4" font-size="11" fill="#51647C" text-anchor="end">中</text>
            <text :x="strip.left - 8" :y="strip.bottom - 2" font-size="11" fill="#51647C" text-anchor="end">右</text>

            <circle
              v-for="(mark, index) in strip.marks"
              :key="`mark-${index}`"
              :cx="mark.x"
              :cy="mark.y"
              r="4.5"
              :fill="mark.color"
              fill-opacity="0.85"
              stroke="#FFFFFF"
              stroke-width="1"
            >
              <title>{{ mark.tip }}</title>
            </circle>

            <text :x="strip.left" :y="strip.height - 12" font-size="11" fill="#51647C">起点</text>
            <text :x="strip.width - strip.right" :y="strip.height - 12" font-size="11" fill="#51647C" text-anchor="end">终点</text>
            <text :x="strip.left + strip.axisWidth / 2" :y="strip.height - 12" font-size="11" fill="#51647C" text-anchor="middle">
              共 {{ strip.count }} 段（沿焊缝长度方向）
            </text>
          </svg>
        </div>
        <div class="row" style="margin-top: 8px">
          <span v-for="item in legend" :key="item.cls" class="badge">
            <span :style="{ background: item.color, width: '7px', height: '7px', borderRadius: '50%' }"></span>
            {{ item.name }}
          </span>
          <span class="card-note">鼠标停在点上，可以看到这一处的类别、置信度和位置。</span>
        </div>
      </div>
    </template>

    <div v-else class="card empty">
      还没有结果。选一张焊缝照片，点“开始检测”，这里会显示原图、结果图、缺陷清单和展开分布条。
    </div>
  </section>
</template>
