<script setup lang="ts">
/**
 * 模型页：有哪些模型、能不能用、指标和阈值是多少，以及现在用哪一个。
 * 切换只改后端的状态，下一次检测立刻用新模型。
 */
import { computed, onMounted, ref } from 'vue'
import { describeError, models, setCurrentModel, type ModelInfo } from '../api/client'
import { clsText, metricsText, num, thresholdText } from '../utils/format'

const items = ref<ModelInfo[]>([])
const current = ref('')
const loading = ref(false)
const error = ref<{ message: string; hint: string } | null>(null)
const switching = ref('')
const message = ref('')

const readyCount = computed(() => items.value.filter((item) => item.ready).length)

async function load(): Promise<void> {
  loading.value = true
  error.value = null
  try {
    const result = await models()
    items.value = result.items
    current.value = result.current
  } catch (cause) {
    error.value = describeError(cause)
    items.value = []
    current.value = ''
  } finally {
    loading.value = false
  }
}

async function use(ref_: string): Promise<void> {
  switching.value = ref_
  error.value = null
  message.value = ''
  try {
    const result = await setCurrentModel(ref_)
    current.value = result.current
    message.value = `已切换到 ${result.current}，下一次检测就用它。`
    await load()
  } catch (cause) {
    error.value = describeError(cause)
  } finally {
    switching.value = ''
  }
}

function classesText(item: ModelInfo): string {
  const list = item.classes || []
  if (!list.length) return '未给出'
  return list.map((cls) => clsText(cls, item.display_names)).join(' / ')
}

onMounted(load)
</script>

<template>
  <section class="page">
    <header class="page-head">
      <h2>模型管理</h2>
      <p class="lead">
        这里列出工作目录里所有可用的模型：能不能直接推理、指标如何、判定阈值多少。切换当前模型后，检测页马上用新的那一个。
      </p>
    </header>

    <div class="card">
      <div class="card-head">
        <h3>当前模型</h3>
        <span class="row">
          <span class="badge mild">{{ current || '未设置' }}</span>
          <span class="card-note">共 {{ items.length }} 个模型，可用 {{ readyCount }} 个</span>
          <button class="btn small" :disabled="loading" @click="load">刷新列表</button>
        </span>
      </div>
      <p class="card-note">
        权重文件缺失或导出不完整的模型会标“未就绪”，不能直接切过去；先补齐文件再刷新。
      </p>

      <div v-if="message" class="notice ok" style="margin-top: 12px">
        <strong>{{ message }}</strong>
      </div>
      <div v-if="error" class="notice error" style="margin-top: 12px">
        <strong>取模型列表失败：{{ error.message }}</strong>
        <span class="hint">怎么办：{{ error.hint }}</span>
      </div>
    </div>

    <div v-if="loading" class="card loading">正在读取模型清单…</div>

    <div v-else-if="!items.length && !error" class="card empty">
      一个模型都没有。先用训练或导出流程产出一个权重，再回到这里刷新。
    </div>

    <div v-else class="grid two">
      <div v-for="item in items" :key="item.ref" class="card model">
        <div class="card-head">
          <h3>
            {{ item.display_name || item.ref }}
            <span v-if="item.current" class="badge ok">当前</span>
            <span class="badge" :class="item.ready ? 'mild' : 'bad'">
              {{ item.ready ? '可推理' : '未就绪' }}
            </span>
          </h3>
          <button
            class="btn small"
            :disabled="!item.ready || item.current || switching === item.ref"
            @click="use(item.ref)"
          >
            {{ switching === item.ref ? '切换中…' : item.current ? '正在使用' : '设为当前' }}
          </button>
        </div>

        <dl class="kv">
          <dt>模型编号</dt>
          <dd class="mono">{{ item.ref }}</dd>
          <dt>结构</dt>
          <dd>{{ item.arch || '未给出' }}</dd>
          <dt>数据集</dt>
          <dd>{{ item.dataset || '未给出' }}</dd>
          <dt>类别</dt>
          <dd>{{ classesText(item) }}</dd>
          <dt>阈值</dt>
          <dd>{{ thresholdText(item.thresholds) }}</dd>
          <dt>指标</dt>
          <dd>{{ metricsText(item.metrics) }}</dd>
        </dl>

        <p class="card-note" style="margin-top: 8px">
          阈值决定“算不算一个缺陷”，指标是在哪个数据集上量的就写在这里，报告里引用时要一起写上。
        </p>
      </div>
    </div>

    <div v-if="items.length" class="card">
      <div class="card-head"><h3>阈值与可用性一览</h3><span class="card-note">按编号排序</span></div>
      <div class="table-wrap">
        <table class="table">
          <thead>
            <tr>
              <th>模型</th>
              <th>结构</th>
              <th>阈值</th>
              <th>类别数</th>
              <th>可用</th>
              <th>当前</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="item in items" :key="`row-${item.ref}`">
              <td class="mono">{{ item.ref }}</td>
              <td>{{ item.arch || '—' }}</td>
              <td>{{ thresholdText(item.thresholds) }}</td>
              <td>{{ num(item.classes?.length) }}</td>
              <td>
                <span class="badge" :class="item.ready ? 'ok' : 'bad'">{{ item.ready ? '是' : '否' }}</span>
              </td>
              <td>
                <span v-if="item.current" class="badge mild">是</span>
                <span v-else class="muted">—</span>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  </section>
</template>

<style scoped>
.model {
  display: flex;
  flex-direction: column;
}

.model .kv {
  grid-template-columns: 78px minmax(0, 1fr);
}
</style>
