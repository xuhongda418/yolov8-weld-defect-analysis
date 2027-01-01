<script setup lang="ts">
/** 整站外壳：标题、导航、后端连接状态。 */
import { onMounted, ref } from 'vue'
import { RouterLink, RouterView } from 'vue-router'
import { describeError, health, type Health } from './api/client'

const info = ref<Health | null>(null)
const problem = ref<{ message: string; hint: string } | null>(null)
const checking = ref(true)

const links = [
  { to: '/detect', text: '检测', tip: '单张焊缝图出结果' },
  { to: '/batch', text: '批量', tip: '一批图片或一个 zip' },
  { to: '/history', text: '历史', tip: '按条件查记录' },
  { to: '/stats', text: '统计', tip: '趋势、类别、区段分布' },
  { to: '/trace', text: '追溯', tip: '模型、阈值、数据版本' },
  { to: '/models', text: '模型', tip: '模型清单与切换' },
  { to: '/reviews', text: '复核', tip: '低置信度条目处理' },
]

/** 进页面先问一次后端：连不上就把原因和建议直接写在页头上。 */
async function check(): Promise<void> {
  checking.value = true
  try {
    info.value = await health()
    problem.value = null
  } catch (error) {
    info.value = null
    problem.value = describeError(error)
  } finally {
    checking.value = false
  }
}

onMounted(check)
</script>

<template>
  <div class="app">
    <header class="app-header">
      <div class="app-header-inner">
        <div class="brand">
          <h1>焊缝缺陷检测与区段分析</h1>
          <span class="brand-sub">基于 YOLOv8 · 钢材焊接表面缺陷</span>
          <span class="spacer"></span>
          <span v-if="checking" class="badge">正在连接后端…</span>
          <span v-else-if="info" class="badge ok dot" :title="info.workspace">
            已连接 · {{ info.model.display_name || info.model.ref }} · 数据 {{ info.dataset }}
          </span>
          <button v-else class="btn small" @click="check">重新连接</button>
        </div>

        <nav class="nav">
          <RouterLink v-for="link in links" :key="link.to" :to="link.to" :title="link.tip">
            {{ link.text }}
          </RouterLink>
        </nav>
      </div>
    </header>

    <div v-if="problem" class="app-main" style="padding-bottom: 0">
      <div class="notice error">
        <strong>后端没连上：{{ problem.message }}</strong>
        <span class="hint">怎么办：{{ problem.hint }}</span>
        <span class="hint">
          现在页面能打开，但所有数据都取不到；后端起来后点右上角“重新连接”即可，不用刷新整页。
        </span>
      </div>
    </div>

    <main class="app-main">
      <RouterView />
    </main>

    <footer class="app-footer">
      检测结果以当前模型与阈值为准；有疑问的条目可在“复核”里改过之后回流，参与下一次训练。
    </footer>
  </div>
</template>
