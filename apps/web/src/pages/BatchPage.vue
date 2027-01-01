<script setup lang="ts">
/**
 * 批量页：多张图或一个 zip 提交给后端排队处理，前端轮询进度，完成后逐条列出结果。
 * 轮询只是问“做到哪了”，真正的推理在后端进程里跑。
 */
import { computed, onUnmounted, ref } from 'vue'
import {
  batchStatus,
  createBatch,
  describeError,
  record,
  type BatchStatus,
  type WeldRecord,
} from '../api/client'
import RecordDetail from '../components/RecordDetail.vue'
import UploadBox from '../components/UploadBox.vue'
import { gradeTone, num } from '../utils/format'

const form = ref({ batch: '', station: '' })
const files = ref<File[]>([])
const submitting = ref(false)
const error = ref<{ message: string; hint: string } | null>(null)
const job = ref<BatchStatus | null>(null)
const details = ref<Record<string, WeldRecord>>({})
const loadingDetails = ref(false)
const selected = ref<WeldRecord | null>(null)
const upload = ref<InstanceType<typeof UploadBox> | null>(null)

let timer: number | null = null

const STATUS_TEXT: Record<string, string> = {
  pending: '排队中',
  queued: '排队中',
  running: '处理中',
  processing: '处理中',
  done: '已完成',
  completed: '已完成',
  finished: '已完成',
  failed: '有失败',
}

const percent = computed(() => {
  const current = job.value
  if (!current || !current.total) return 0
  return Math.min(100, Math.round(((current.done + current.failed) / current.total) * 100))
})

const finished = computed(() => {
  const current = job.value
  if (!current) return false
  const status = (current.status || '').toLowerCase()
  if (['done', 'completed', 'finished', 'success', 'failed'].includes(status)) return true
  return current.total > 0 && current.done + current.failed >= current.total
})

/** 逐条结果：后端还没回报时是空数组，别让模板读到 undefined。 */
const rows = computed(() => job.value?.items ?? [])

function stopPolling(): void {
  if (timer !== null) {
    window.clearTimeout(timer)
    timer = null
  }
}

function onPick(picked: File[]): void {
  files.value = picked
  error.value = null
}

function isZip(picked: File[]): boolean {
  return picked.length === 1 && /\.zip$/i.test(picked[0].name)
}

async function submit(): Promise<void> {
  if (!files.value.length) {
    error.value = {
      message: '还没选文件',
      hint: '一次选多张图片，或者选一个打包好的 zip（里面放图片即可）。',
    }
    return
  }
  stopPolling()
  submitting.value = true
  error.value = null
  job.value = null
  details.value = {}
  selected.value = null
  try {
    const created = await createBatch(files.value, {
      batch: form.value.batch.trim(),
      station: form.value.station.trim(),
    })
    job.value = {
      id: created.batch_id,
      status: 'running',
      total: created.total,
      done: 0,
      failed: 0,
      items: [],
    }
    void poll(created.batch_id)
  } catch (cause) {
    error.value = describeError(cause)
  } finally {
    submitting.value = false
  }
}

async function poll(id: string): Promise<void> {
  try {
    const status = await batchStatus(id)
    job.value = status
    if (finished.value) {
      await loadDetails(status)
      return
    }
    timer = window.setTimeout(() => void poll(id), 1200)
  } catch (cause) {
    error.value = describeError(cause)
  }
}

/** 进度里只有 record_id，缺陷数还得逐条取回来；取不到的条目不影响其他条。 */
async function loadDetails(status: BatchStatus): Promise<void> {
  const ids = status.items.map((item) => item.record_id).filter(Boolean)
  if (!ids.length) return
  loadingDetails.value = true
  try {
    const rows = await Promise.all(ids.map((id) => record(id).catch(() => null)))
    const map: Record<string, WeldRecord> = {}
    rows.forEach((row, index) => {
      if (row) map[ids[index]] = row
    })
    details.value = map
  } finally {
    loadingDetails.value = false
  }
}

function open(id: string): void {
  selected.value = details.value[id] ?? null
}

function reset(): void {
  stopPolling()
  files.value = []
  job.value = null
  details.value = {}
  selected.value = null
  error.value = null
  upload.value?.clear()
}

onUnmounted(stopPolling)
</script>

<template>
  <section class="page">
    <header class="page-head">
      <h2>批量检测</h2>
      <p class="lead">
        一次选多张焊缝图，或者直接给一个 zip。后端排队逐张检测，这里显示做到第几张，做完后每条焊缝的缺陷数都会列出来。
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
      </div>

      <UploadBox
        ref="upload"
        multiple
        accept="image/*,.zip"
        hint="多选图片，或选一个 zip（单张检测请到“检测”页）"
        :disabled="submitting"
        @change="onPick"
      />

      <div class="actions">
        <button class="btn primary" :disabled="submitting || !files.length" @click="submit">
          {{ submitting ? '正在提交…' : '提交批量任务' }}
        </button>
        <button class="btn" :disabled="submitting" @click="reset">清空</button>
        <span v-if="isZip(files)" class="badge">按 zip 上传</span>
        <span v-else-if="files.length" class="badge">{{ files.length }} 张图片</span>
      </div>

      <div v-if="error" class="notice error" style="margin-top: 12px">
        <strong>批量任务没跑起来：{{ error.message }}</strong>
        <span class="hint">怎么办：{{ error.hint }}</span>
        <span class="hint">已经成功的几张不会重复处理，改好再提交一次即可。</span>
      </div>
    </div>

    <div v-if="job" class="card">
      <div class="card-head">
        <h3>任务 {{ job.id }}</h3>
        <span class="row">
          <span class="badge" :class="finished ? 'ok' : 'mild'">
            {{ STATUS_TEXT[(job.status || '').toLowerCase()] || job.status }}
          </span>
          <span class="card-note">共 {{ num(job.total) }} 张 · 完成 {{ num(job.done) }} · 失败 {{ num(job.failed) }}</span>
        </span>
      </div>

      <div class="progress"><span :style="{ width: `${percent}%` }"></span></div>
      <p class="card-note" style="margin-top: 6px">
        {{ finished ? '任务已经结束，下面列出每条焊缝的结果。' : `正在处理：${percent}%，每 1.2 秒自动刷新一次，不要关页面。` }}
      </p>

      <h4 style="margin: 16px 0 8px">逐条结果</h4>
      <div v-if="!rows.length" class="empty">后端还没回报任何条目，等一下再看。</div>
      <div v-else class="table-wrap">
        <table class="table">
          <thead>
            <tr>
              <th>#</th>
              <th>记录</th>
              <th>状态</th>
              <th>缺陷数</th>
              <th>等级</th>
              <th></th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="item in rows" :key="item.idx">
              <td>{{ item.idx }}</td>
              <td class="mono">{{ item.record_id || '—' }}</td>
              <td>
                <span v-if="item.error" class="badge bad">失败</span>
                <span v-else-if="details[item.record_id]" class="badge ok">完成</span>
                <span v-else class="badge">处理中</span>
              </td>
              <td>{{ details[item.record_id] ? num(details[item.record_id].defect_count) : '—' }}</td>
              <td>
                <span
                  v-if="details[item.record_id]"
                  class="badge"
                  :class="gradeTone(details[item.record_id].grade?.name)"
                >
                  {{ details[item.record_id].grade?.name }} {{ details[item.record_id].grade?.text }}
                </span>
                <span v-else>—</span>
              </td>
              <td>
                <button
                  v-if="details[item.record_id]"
                  class="btn small"
                  @click="open(item.record_id)"
                >
                  看详情
                </button>
                <span v-if="item.error" class="muted wrap" :title="item.error">{{ item.error }}</span>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
      <p v-if="loadingDetails" class="loading" style="margin-top: 10px">正在取回每条焊缝的缺陷数…</p>
    </div>

    <RecordDetail
      v-if="selected"
      :record="selected"
      empty-text="选中一条记录就能看图"
    />
    <div v-else-if="job && finished && !rows.length" class="card empty">
      任务结束了，但没有任何条目。检查一下上传的文件是不是图片或含图片的 zip。
    </div>
  </section>
</template>
