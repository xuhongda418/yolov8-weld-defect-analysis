<script setup lang="ts">
/** 拖拽或点选文件。单张检测与批量上传共用，靠 multiple 区分。 */
import { computed, ref } from 'vue'
import { bytesText } from '../utils/format'

const props = withDefaults(
  defineProps<{
    multiple?: boolean
    accept?: string
    hint?: string
    title?: string
    disabled?: boolean
  }>(),
  {
    multiple: false,
    accept: 'image/*',
    hint: '',
    title: '把文件拖到这里，或点击选择',
    disabled: false,
  },
)

const emit = defineEmits<{ (event: 'change', files: File[]): void }>()

const input = ref<HTMLInputElement | null>(null)
const picking = ref(false)
const files = ref<File[]>([])

const totalSize = computed(() => files.value.reduce((sum, file) => sum + file.size, 0))

function open(): void {
  if (!props.disabled) input.value?.click()
}

function take(list: FileList | null): void {
  if (!list || !list.length) return
  const picked = props.multiple ? Array.from(list) : Array.from(list).slice(0, 1)
  files.value = picked
  emit('change', picked)
}

function onChange(event: Event): void {
  const target = event.target as HTMLInputElement
  take(target.files)
  target.value = ''
}

function onDrop(event: DragEvent): void {
  picking.value = false
  if (props.disabled) return
  take(event.dataTransfer?.files ?? null)
}

function clear(): void {
  files.value = []
  emit('change', [])
}

defineExpose({ clear })
</script>

<template>
  <div class="upload">
    <div
      class="drop"
      :class="{ picking, disabled }"
      role="button"
      tabindex="0"
      @click="open"
      @keydown.enter.prevent="open"
      @dragover.prevent="picking = true"
      @dragleave.prevent="picking = false"
      @drop.prevent="onDrop"
    >
      <strong>{{ title }}</strong>
      <span v-if="hint" class="hint">{{ hint }}</span>
      <span v-else class="hint">支持 jpg / png / bmp，也可以直接拖进来</span>
    </div>
    <input
      ref="input"
      type="file"
      class="hidden-input"
      :multiple="multiple"
      :accept="accept"
      :disabled="disabled"
      @change="onChange"
    />

    <div v-if="files.length" class="picked">
      <div class="row between">
        <span class="muted">
          已选 {{ files.length }} 个文件，共 {{ bytesText(totalSize) }}
        </span>
        <button class="btn small" :disabled="disabled" @click="clear">清空</button>
      </div>
      <ul class="file-list">
        <li v-for="(file, index) in files" :key="`${file.name}-${index}`">
          <span class="name">{{ file.name }}</span>
          <span class="muted">{{ bytesText(file.size) }}</span>
        </li>
      </ul>
      <p v-if="!multiple && files.length > 1" class="muted">单张检测只用第一个文件。</p>
    </div>
  </div>
</template>

<style scoped>
.upload {
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.drop {
  border: 1.5px dashed #c8d4e0;
  border-radius: var(--radius);
  background: #fafcfd;
  padding: 22px 16px;
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 4px;
  cursor: pointer;
  text-align: center;
  transition: border-color 0.15s, background 0.15s;
}

.drop:hover,
.drop.picking {
  border-color: var(--accent);
  background: var(--accent-soft);
}

.drop.disabled {
  opacity: 0.55;
  cursor: not-allowed;
}

.drop strong {
  font-weight: 600;
}

.hint {
  font-size: 12.5px;
  color: var(--muted);
}

.hidden-input {
  display: none;
}

.picked {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.file-list {
  margin: 0;
  padding: 0;
  list-style: none;
  display: flex;
  flex-direction: column;
  gap: 4px;
  max-height: 168px;
  overflow-y: auto;
  font-size: 12.5px;
}

.file-list li {
  display: flex;
  justify-content: space-between;
  gap: 12px;
  border-bottom: 1px dashed var(--line);
  padding-bottom: 4px;
}

.file-list .name {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
</style>
