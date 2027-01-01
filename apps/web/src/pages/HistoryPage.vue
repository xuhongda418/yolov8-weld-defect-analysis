<script setup lang="ts">
/**
 * 历史页：按批次、工位、类别、日期筛记录，分页看，点一行展开这条焊缝的全部结果。
 * 导出 records.csv 会把当前筛选条件原样带给后端。
 */
import { computed, onMounted, ref } from 'vue'
import {
  describeError,
  downloadCsv,
  record,
  records,
  type RecordListResponse,
  type WeldRecord,
} from '../api/client'
import RecordDetail from '../components/RecordDetail.vue'
import RecordTable from '../components/RecordTable.vue'
import { CLASS_TEXT } from '../utils/format'

const SIZE = 20

const filters = ref({ batch: '', station: '', cls: '', dateFrom: '', dateTo: '' })
const page = ref(1)
const data = ref<RecordListResponse | null>(null)
const loading = ref(false)
const error = ref<{ message: string; hint: string } | null>(null)

const selectedId = ref('')
const detail = ref<WeldRecord | null>(null)
const detailLoading = ref(false)
const detailError = ref<{ message: string; hint: string } | null>(null)

const exporting = ref(false)
const exportMessage = ref('')
const exportError = ref<{ message: string; hint: string } | null>(null)

const classOptions = Object.entries(CLASS_TEXT).map(([value, text]) => ({ value, text }))

const total = computed(() => data.value?.total ?? 0)
const pages = computed(() => Math.max(1, Math.ceil(total.value / SIZE)))

function params() {
  return {
    batch: filters.value.batch.trim(),
    station: filters.value.station.trim(),
    cls: filters.value.cls,
    date_from: filters.value.dateFrom,
    date_to: filters.value.dateTo,
  }
}

async function load(): Promise<void> {
  loading.value = true
  error.value = null
  try {
    data.value = await records({ ...params(), page: page.value, size: SIZE })
  } catch (cause) {
    error.value = describeError(cause)
    data.value = null
  } finally {
    loading.value = false
  }
}

function search(): void {
  page.value = 1
  selectedId.value = ''
  detail.value = null
  void load()
}

function reset(): void {
  filters.value = { batch: '', station: '', cls: '', dateFrom: '', dateTo: '' }
  search()
}

function turn(delta: number): void {
  const next = page.value + delta
  if (next < 1 || next > pages.value) return
  page.value = next
  void load()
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

async function exportCsv(): Promise<void> {
  exporting.value = true
  exportMessage.value = ''
  exportError.value = null
  try {
    const name = await downloadCsv('records', params())
    exportMessage.value = `已导出 ${name}（共 ${total.value} 条按当前筛选条件）。`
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
      <h2>历史记录</h2>
      <p class="lead">
        所有检测过的焊缝都在这里。按批次、工位、缺陷类别和日期筛，点任意一行能看到当时的原图、结果图、缺陷清单与区段统计。
      </p>
    </header>

    <div class="card">
      <div class="form-grid">
        <div class="field">
          <label>批次</label>
          <input v-model="filters.batch" type="text" placeholder="全部" @keydown.enter="search" />
        </div>
        <div class="field">
          <label>工位</label>
          <input v-model="filters.station" type="text" placeholder="全部" @keydown.enter="search" />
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
        <div class="field">
          <label>起始日期</label>
          <input v-model="filters.dateFrom" type="date" />
        </div>
        <div class="field">
          <label>截止日期</label>
          <input v-model="filters.dateTo" type="date" />
        </div>
      </div>
      <div class="actions">
        <button class="btn primary" :disabled="loading" @click="search">
          {{ loading ? '查询中…' : '查询' }}
        </button>
        <button class="btn" :disabled="loading" @click="reset">重置条件</button>
        <button class="btn" :disabled="exporting" @click="exportCsv">
          {{ exporting ? '导出中…' : '导出 records.csv' }}
        </button>
        <span class="card-note">共 {{ total }} 条，第 {{ page }} / {{ pages }} 页</span>
      </div>

      <div v-if="exportMessage" class="notice ok" style="margin-top: 12px">
        <strong>{{ exportMessage }}</strong>
        <span class="hint">文件在浏览器的下载目录里，用 Excel 打开即可。</span>
      </div>
      <div v-if="exportError" class="notice error" style="margin-top: 12px">
        <strong>导出失败：{{ exportError.message }}</strong>
        <span class="hint">怎么办：{{ exportError.hint }}</span>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <h3>记录列表</h3>
        <span class="card-note">点一行看详情</span>
      </div>
      <RecordTable
        :rows="data?.items ?? []"
        :loading="loading"
        :error="error"
        :selected-id="selectedId"
        empty-text="这些条件下没有记录。放宽日期、清空批次/工位，或先去“检测”页跑一张。"
        @open="open"
      />

      <div class="pager">
        <button class="btn small" :disabled="page <= 1 || loading" @click="turn(-1)">上一页</button>
        <span>第 {{ page }} / {{ pages }} 页</span>
        <button class="btn small" :disabled="page >= pages || loading" @click="turn(1)">下一页</button>
      </div>
    </div>

    <div v-if="detailError" class="notice error">
      <strong>这条记录打不开：{{ detailError.message }}</strong>
      <span class="hint">怎么办：{{ detailError.hint }}</span>
    </div>

    <RecordDetail
      :record="detail"
      :loading="detailLoading"
      empty-text="点上方列表里的一行，这里显示这条焊缝的原图、结果图与缺陷清单。"
    />
  </section>
</template>
