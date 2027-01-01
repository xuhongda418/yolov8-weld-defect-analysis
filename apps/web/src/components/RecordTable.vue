<script setup lang="ts">
/** 记录表格：历史、批量、追溯三处共用，点一行就把这条记录交给父组件。 */
import type { WeldRecord } from '../api/client'
import { gradeTone, num, pct, timeText } from '../utils/format'

withDefaults(
  defineProps<{
    rows: WeldRecord[]
    loading?: boolean
    error?: { message: string; hint: string } | null
    emptyText?: string
    selectedId?: string
  }>(),
  { loading: false, error: null, emptyText: '没有符合条件的记录', selectedId: '' },
)

const emit = defineEmits<{ (event: 'open', row: WeldRecord): void }>()

function onClick(row: WeldRecord): void {
  emit('open', row)
}
</script>

<template>
  <div class="table-wrap">
    <table class="table">
      <thead>
        <tr>
          <th>检测时间</th>
          <th>批次</th>
          <th>工位</th>
          <th>焊缝编号</th>
          <th>缺陷数</th>
          <th>面积占比</th>
          <th>等级</th>
          <th>模型</th>
        </tr>
      </thead>
      <tbody>
        <tr v-if="loading">
          <td colspan="8" class="table-empty">正在读取记录…</td>
        </tr>
        <tr v-else-if="error">
          <td colspan="8" class="table-empty">
            <div class="notice error" style="text-align: left">
              <strong>读取记录失败：{{ error.message }}</strong>
              <span class="hint">怎么办：{{ error.hint }}</span>
            </div>
          </td>
        </tr>
        <tr v-else-if="!rows.length">
          <td colspan="8" class="table-empty">{{ emptyText }}</td>
        </tr>
        <template v-else>
          <tr
            v-for="row in rows"
            :key="row.id"
            class="clickable"
            :class="{ selected: row.id === selectedId }"
            @click="onClick(row)"
          >
            <td>{{ timeText(row.created_at) }}</td>
            <td>{{ row.batch || '—' }}</td>
            <td>{{ row.station || '—' }}</td>
            <td>{{ row.weld_no || row.id }}</td>
            <td>{{ num(row.defect_count, 0) }}</td>
            <td>{{ pct(row.area_ratio, 2) }}</td>
            <td>
              <span class="badge" :class="gradeTone(row.grade?.name)">
                {{ row.grade?.name || '—' }} {{ row.grade?.text || '' }}
              </span>
            </td>
            <td :title="row.model_ref">{{ row.model_name || row.model_ref || '—' }}</td>
          </tr>
        </template>
      </tbody>
    </table>
  </div>
</template>
