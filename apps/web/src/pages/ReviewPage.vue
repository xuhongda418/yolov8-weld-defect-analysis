<script setup lang="ts">
/**
 * 复核页：模型不太确定的检测（置信度低、两类分数接近）由人看一眼改过来。
 * 改完的条目会写进复核队列，导出回流后进入下一次训练的数据里。
 */
import { computed, onMounted, ref } from 'vue'
import {
  correctReview,
  describeError,
  exportReviews,
  reviews,
  type CorrectPayload,
  type ReviewItem,
} from '../api/client'
import { CLASS_TEXT, clsText, pct } from '../utils/format'

interface Draft {
  cls: string
  x1: string
  y1: string
  x2: string
  y2: string
  drop: boolean
  note: string
}

const STATUS_TEXT: Record<string, string> = {
  pending: '待复核',
  confirmed: '确认无误',
  fixed: '已修正',
  dropped: '标为误报',
}

const items = ref<ReviewItem[]>([])
const stats = ref<Record<string, number>>({})
const loading = ref(false)
const error = ref<{ message: string; hint: string } | null>(null)
const message = ref('')
const savingId = ref('')
const itemErrors = ref<Record<string, { message: string; hint: string }>>({})
const drafts = ref<Record<string, Draft>>({})
const exporting = ref(false)
const exportResult = ref<{ images: number; dir: string } | null>(null)
const exportError = ref<{ message: string; hint: string } | null>(null)

const classOptions = computed(() => {
  const known = Object.keys(CLASS_TEXT)
  for (const item of items.value) {
    if (item.cls && !known.includes(item.cls)) known.push(item.cls)
    if (item.cls_fixed && !known.includes(item.cls_fixed)) known.push(item.cls_fixed)
  }
  return known.map((cls) => ({ value: cls, text: clsText(cls) }))
})

function makeDraft(item: ReviewItem): Draft {
  const box = item.box_fixed?.length ? item.box_fixed : item.box
  return {
    cls: item.cls_fixed || item.cls,
    x1: box?.[0] !== undefined ? String(Math.round(box[0])) : '',
    y1: box?.[1] !== undefined ? String(Math.round(box[1])) : '',
    x2: box?.[2] !== undefined ? String(Math.round(box[2])) : '',
    y2: box?.[3] !== undefined ? String(Math.round(box[3])) : '',
    drop: item.status === 'dropped',
    note: item.note || '',
  }
}

/** 拉到条目后一次性铺好表单，避免渲染时改状态。 */
function fillDrafts(list: ReviewItem[]): void {
  const next: Record<string, Draft> = {}
  for (const item of list) next[item.id] = makeDraft(item)
  drafts.value = next
}

function boxNums(draft: Draft): number[] | null {
  const nums = [draft.x1, draft.y1, draft.x2, draft.y2].map((value) => Number(value))
  if (nums.some((value) => !Number.isFinite(value) || value < 0)) return null
  if (nums[2] <= nums[0] || nums[3] <= nums[1]) return null
  return nums
}

function buildPayload(item: ReviewItem, draft: Draft): CorrectPayload {
  const payload: CorrectPayload = {}
  if (draft.cls && draft.cls !== (item.cls_fixed || item.cls)) payload.cls = draft.cls
  const box = boxNums(draft)
  if (box && box.join(',') !== (item.box_fixed?.length ? item.box_fixed : item.box).join(',')) {
    payload.box = box
  }
  if (draft.note.trim()) payload.note = draft.note.trim()
  return payload
}

async function load(): Promise<void> {
  loading.value = true
  error.value = null
  try {
    const result = await reviews('pending')
    items.value = result.items
    stats.value = result.stats || {}
    fillDrafts(result.items)
    itemErrors.value = {}
  } catch (cause) {
    error.value = describeError(cause)
    items.value = []
    stats.value = {}
  } finally {
    loading.value = false
  }
}

async function save(item: ReviewItem, draft: Draft, drop = false): Promise<void> {
  itemErrors.value = { ...itemErrors.value, [item.id]: { message: '', hint: '' } }
  const payload = drop ? { drop: true, note: draft.note.trim() } : buildPayload(item, draft)
  if (!drop) {
    if (draft.x1 || draft.y1 || draft.x2 || draft.y2) {
      if (!boxNums(draft)) {
        itemErrors.value = {
          ...itemErrors.value,
          [item.id]: {
            message: '框的数值不对',
            hint: '按 x1,y1,x2,y2 填整数像素，要满足 x2 > x1、y2 > y1，留空表示不改框。',
          },
        }
        return
      }
    }
    if (!Object.keys(payload).length) {
      itemErrors.value = {
        ...itemErrors.value,
        [item.id]: {
          message: '没有要改的内容',
          hint: '改一下类别、填一个新框，或者写一句备注；确认无误也可以只写备注。',
        },
      }
      return
    }
  }
  savingId.value = item.id
  message.value = ''
  try {
    await correctReview(item.id, payload)
    message.value = drop
      ? `已把 ${item.id} 标为误报，它不会出现在训练正样本里。`
      : `已保存 ${item.id} 的复核结果。`
    await load()
  } catch (cause) {
    itemErrors.value = { ...itemErrors.value, [item.id]: describeError(cause) }
  } finally {
    savingId.value = ''
  }
}

async function exportBackflow(): Promise<void> {
  exporting.value = true
  exportResult.value = null
  exportError.value = null
  try {
    exportResult.value = await exportReviews()
  } catch (cause) {
    exportError.value = describeError(cause)
  } finally {
    exporting.value = false
  }
}

function fileName(path: string): string {
  if (!path) return '—'
  const parts = path.split(/[\\/]/)
  return parts[parts.length - 1] || path
}

onMounted(load)
</script>

<template>
  <section class="page">
    <header class="page-head">
      <h2>复核队列</h2>
      <p class="lead">
        置信度偏低、或者两类分数贴得很近的检测会进这里。人改一条，模型就多一个可靠的样本——这是“越用越准”的那条路。
      </p>
    </header>

    <div class="card">
      <div class="card-head">
        <h3>
          待处理
          <span class="badge warn">{{ stats.pending ?? items.length }} 条</span>
        </h3>
        <span class="row">
          <span class="badge ok">已修正 {{ stats.fixed ?? 0 }}</span>
          <span class="badge mild">确认无误 {{ stats.confirmed ?? 0 }}</span>
          <span class="badge bad">误报 {{ stats.dropped ?? 0 }}</span>
          <button class="btn small" :disabled="loading" @click="load">刷新</button>
          <button class="btn primary small" :disabled="exporting" @click="exportBackflow">
            {{ exporting ? '导出中…' : '导出回流' }}
          </button>
        </span>
      </div>
      <p class="card-note">
        导出回流会把已修正、确认无误、标为误报的条目写成一份新数据目录（误报的留图不写框，作为负样本），下次训练就能带上。
      </p>

      <div v-if="message" class="notice ok" style="margin-top: 12px">
        <strong>{{ message }}</strong>
      </div>
      <div v-if="error" class="notice error" style="margin-top: 12px">
        <strong>复核队列读取失败：{{ error.message }}</strong>
        <span class="hint">怎么办：{{ error.hint }}</span>
      </div>
      <div v-if="exportResult" class="notice ok" style="margin-top: 12px">
        <strong>回流完成：写出 {{ exportResult.images }} 张图片。</strong>
        <span class="hint">目录：<span class="mono">{{ exportResult.dir }}</span></span>
      </div>
      <div v-if="exportError" class="notice error" style="margin-top: 12px">
        <strong>导出回流失败：{{ exportError.message }}</strong>
        <span class="hint">怎么办：{{ exportError.hint }}</span>
        <span class="hint">队列里还没有处理过的条目时也会失败，先改几条再导出。</span>
      </div>
    </div>

    <div v-if="loading" class="card loading">正在读取待复核条目…</div>

    <div v-else-if="!items.length" class="card empty">
      队列是空的。要么都处理完了，要么还没有收集过——检测/批量跑过之后，低置信度的条目会自动进来。
    </div>

    <div v-else class="card">
      <div class="card-head"><h3>逐条处理（{{ items.length }} 条）</h3><span class="card-note">改完点保存，条目立刻从队列里消失</span></div>

      <div v-for="item in items" :key="item.id" class="review-item">
        <div class="row between">
          <span class="mono">{{ item.id }}</span>
          <span class="review-meta">
            <span>来源 {{ item.run || '—' }} · 帧 {{ item.frame }}</span>
            <span>图片 {{ fileName(item.image) }}</span>
            <span>
              模型判定
              <span class="badge">{{ clsText(item.cls) }}</span>
              置信度 {{ pct(item.conf, 1) }}
            </span>
            <span class="badge warn">{{ item.reason || '置信度偏低' }}</span>
          </span>
        </div>

        <div class="review-form">
          <div class="field">
            <label>改成类别</label>
            <select v-model="drafts[item.id].cls">
              <option v-for="option in classOptions" :key="option.value" :value="option.value">
                {{ option.text }}
              </option>
            </select>
          </div>
          <div class="field">
            <label>x1</label>
            <input v-model="drafts[item.id].x1" type="text" inputmode="numeric" />
          </div>
          <div class="field">
            <label>y1</label>
            <input v-model="drafts[item.id].y1" type="text" inputmode="numeric" />
          </div>
          <div class="field">
            <label>x2</label>
            <input v-model="drafts[item.id].x2" type="text" inputmode="numeric" />
          </div>
          <div class="field">
            <label>y2</label>
            <input v-model="drafts[item.id].y2" type="text" inputmode="numeric" />
          </div>
          <div class="field">
            <label>原始框</label>
            <span class="mono muted">[{{ (item.box || []).map((v) => Math.round(v)).join(', ') }}]</span>
          </div>
          <div class="field note">
            <label>备注（写清为什么改，之后回看有用）</label>
            <textarea v-model="drafts[item.id].note" rows="2" placeholder="例如：边缘反光被认成气孔，实际是飞溅"></textarea>
          </div>
        </div>

        <div class="row">
          <button class="btn primary small" :disabled="savingId === item.id" @click="save(item, drafts[item.id])">
            {{ savingId === item.id ? '保存中…' : '保存修正' }}
          </button>
          <button class="btn small" :disabled="savingId === item.id" @click="save(item, drafts[item.id], true)">
            标为误报
          </button>
          <span class="card-note">不改类别和框、只写备注保存，表示“确认无误”。</span>
        </div>

        <div v-if="itemErrors[item.id]?.message" class="notice error">
          <strong>这条没保存成功：{{ itemErrors[item.id].message }}</strong>
          <span class="hint">怎么办：{{ itemErrors[item.id].hint }}</span>
        </div>
      </div>
    </div>
  </section>
</template>
