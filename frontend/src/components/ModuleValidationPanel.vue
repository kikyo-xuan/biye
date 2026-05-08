<script setup lang="ts">
import { computed } from 'vue'
import type { ModuleValidationSummary } from '../utils/moduleValidation'

const props = defineProps<{
  summary: ModuleValidationSummary
}>()

const toneLabel = computed(() => {
  if (props.summary.tone === 'success') return '可提交'
  if (props.summary.tone === 'warning') return '建议复核'
  return '需处理'
})
</script>

<template>
  <section class="validation-panel">
    <div class="validation-summary">
      <div>
        <div class="eyebrow">数据校验</div>
        <strong>{{ summary.title }}</strong>
        <p>{{ summary.description }}</p>
      </div>
      <span class="tag" :class="summary.tone">{{ toneLabel }}</span>
    </div>

    <div v-if="summary.items.length" class="validation-grid">
      <article v-for="item in summary.items" :key="`${item.label}-${item.detail}`" class="validation-item" :class="item.tone">
        <small>{{ item.label }}</small>
        <p>{{ item.detail }}</p>
      </article>
    </div>
  </section>
</template>
