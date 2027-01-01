<script setup lang="ts">
/**
 * 追溯页：给一个批次/工位/类别，回答“这批结果是谁算的”——当时的模型、阈值、数据版本，
 * 以及每条记录各自的模型与阈值快照。复核队列还有几条没处理也在这里看得到。
 */
import { computed, onMounted, ref } from 'vue'
import { RouterLink } from 'vue-router'
import { describeError, record, trace, type TraceResponse, type WeldRecord } from '../api/client'
import RecordDetail from '../components/RecordDetail.vue'
import RecordTable from '../components/RecordTable.vue'
import { CLASS_TEXT, num, pct, thresholdText } from '../utils/format'

const filters = ref({ batch: '', station: '', cls: '' })
const data = ref<TraceResponse | null>(null)
const loading = ref(false)
const error = ref<{ message: string; hint: string } | null>(null)

const selectedId = ref('')
const detail = ref<WeldRecord | null>(null)
const detailLoading = ref(false)
const detailError = ref<{ message: string; hint: string } | null>(null)

const classOptions = Object.keys(CLASS_TEXT).map((value) => ({ value, text: CLASS_TEXT[value] }))

const SUMMARY_TEXT: Record<string, string> = {
  records: '记录条数',
  welds: '焊缝条数',
  defects: '缺陷总数',
  defective: '不合格焊缝',
  defect_rate: '缺陷率',
  batches: '批次数',
  stations: '工位数',
  length_m: '焊缝总长（m）',
  count: '缺陷数',
}

const summaryRows = computed(() => {
  const summary = data.value?.summary
  if (!summary) return []
  return Object.entries(summary).map(([key, value]) => ({
    key,
    label: SUMMARY_TEXT[key] || key,
    text: key.includes('rate') ? pct(Number(value), 1) : String(value),
  }))
})

const chain = computed(() => data.value?.chain ?? null)

async function load(): Promise<void> {
  loading.value = true
  error.value = null
  selectedId.value = ''
  detail.value = null
  try {
    data.value = await trace({
      batch: filters.value.batch.trim(),
      station: filters.value.station.trim(),
      cls: filters.value.cls,
    })
  } catch (cause) {
    error.value = describeError(cause)
    data.value = null
  } finally {
    loading.value = false
  }
}

async function open(row: WeldRecord): Promise<void> {
  selectedId.value = row.id
  detailLoading.value = true
  detailError.value = null
  try {
    detail.value = await record(row.id)
  } catch (cause) {
    detail.value = null
    detailError.value = describeError(cause)
  } finally {
    detailLoading.value = false
  }
}

onMounted(load)
</script>

<template>
  <section class="page">
    <header class="page-head">
      <h2>结果追溯</h2>
      <p class="lead">
        报告里的数字要能追到源头：这批结果是哪个模型、用什么阈值、在哪个数据版本上算出来的，复核队列里还有多少条没处理，这里一条条列清楚。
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
          <label>缺陷类别</label>
          <select v-model="filters.cls">
            <option value="">全部</option>
            <option v-for="item in classOptions" :key="item.value" :value="item.value">
              {{ item.text }}
            </option>
          </select>
        </div>
      </div>
      <div class="actions">
        <button class="btn primary" :disabled="loading" @click="load">
          {{ loading ? '查询中…' : '追溯' }}
        </button>
        <span class="card-note">类别筛的是“含这类缺陷的记录”，不改变记录里的其他缺陷。</span>
      </div>

      <div v-if="error" class="notice error" style="margin-top: 12px">
        <strong>追溯失败：{{ error.message }}</strong>
        <span class="hint">怎么办：{{ error.hint }}</span>
      </div>
    </div>

    <div v-if="loading" class="card loading">正在取链路与记录…</div>

    <div v-else-if="chain" class="card">
      <div class="card-head">
        <h3>这条链路</h3>
        <span class="card-note">从模型到数据，一路能对得上</span>
      </div>
      <div class="chain">
        <div class="step">
          <span class="step-tag">当前模型</span>
          <strong>{{ chain.model || '未给出' }}</strong>
          <span class="card-note">前提是这批记录用的也是它，逐条看下方“模型”列</span>
        </div>
        <div class="arrow">→</div>
        <div class="step">
          <span class="step-tag">判定阈值</span>
          <strong>{{ thresholdText(chain.thresholds) }}</strong>
          <span class="card-note">低于阈值的不计为缺陷，改阈值会改变等级</span>
        </div>
        <div class="arrow">→</div>
        <div class="step">
          <span class="step-tag">数据版本</span>
          <strong>{{ chain.dataset || '未给出' }}</strong>
          <span class="card-note">模型训练与评估所用的数据集名</span>
        </div>
        <div class="arrow">→</div>
        <div class="step">
          <span class="step-tag">复核待处理</span>
          <strong>{{ num(chain.reviews) }} 条</strong>
          <span class="card-note">
            处理完可在“复核”页导出回流
            <RouterLink to="/reviews">去处理</RouterLink>
          </span>
        </div>
      </div>

      <div v-if="summaryRows.length" class="summary">
        <span v-for="row in summaryRows" :key="row.key" class="badge">
          {{ row.label }}：{{ row.text }}
        </span>
      </div>
    </div>

    <div v-if="!loading && data" class="card">
      <div class="card-head">
        <h3>相关记录（{{ data.records.length }} 条）</h3>
        <span class="card-note">点一行看这条焊缝当时的模型、阈值与缺陷清单</span>
      </div>
      <RecordTable
        :rows="data.records"
        :selected-id="selectedId"
        empty-text="这些条件下没有记录。清空批次或工位再查一次。"
        @open="open"
      />
    </div>

    <div v-if="detailError" class="notice error">
      <strong>这条记录打不开：{{ detailError.message }}</strong>
      <span class="hint">怎么办：{{ detailError.hint }}</span>
    </div>

    <RecordDetail
      :record="detail"
      :loading="detailLoading"
      empty-text="点上方列表里的一行，这里会给出这条记录当时的模型与阈值快照。"
    />
  </section>
</template>

<style scoped>
.chain {
  display: flex;
  align-items: stretch;
  gap: 8px;
  flex-wrap: wrap;
}

.step {
  flex: 1 1 180px;
  min-width: 170px;
  border: 1px solid var(--line);
  border-radius: 8px;
  padding: 10px 12px;
  background: #fafcfd;
  display: flex;
  flex-direction: column;
  gap: 3px;
}

.step-tag {
  font-size: 12px;
  color: var(--muted);
}

.step strong {
  font-size: 14px;
  word-break: break-all;
}

.arrow {
  align-self: center;
  color: var(--muted);
}

.summary {
  display: flex;
  gap: 8px;
  flex-wrap: wrap;
  margin-top: 12px;
}
</style>
