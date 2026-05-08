<script setup lang="ts">
import { computed, onMounted, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { deleteTask, fetchTask } from '../services/api'
import type { TaskRecord } from '../types/api'

const route = useRoute()
const router = useRouter()
const task = ref<TaskRecord | null>(null)
const loading = ref(false)
const pageError = ref('')

const metricItems = computed(() => task.value?.result?.metrics ?? [])
const isRenderableImage = (image?: string | null) => {
  if (!image) return false
  const lower = image.toLowerCase()
  return !lower.endsWith('.tif') && !lower.endsWith('.tiff')
}
const withCacheBust = (image?: string | null) => {
  if (!image) return ''
  const stamp = encodeURIComponent(task.value?.updated_at || task.value?.completed_at || '')
  return stamp ? `${image}${image.includes('?') ? '&' : '?'}v=${stamp}` : image
}

const imageItems = computed(() => {
  const result = task.value?.result
  if (!result) return []
  const items: Array<{ label: string; image: string }> = []
  const pushIf = (label: string, image?: string | null) => {
    if (image && isRenderableImage(image)) items.push({ label, image: withCacheBust(image) })
  }
  pushIf('主图', result.main_image)
  pushIf('结果图', result.secondary_image)
  pushIf('补全前', result.before_image)
  pushIf('补全后', result.after_image)
  pushIf('变化图', result.difference_image)
  pushIf('参考图', result.reference_image)
  pushIf('重建图', result.reconstruction_image)
  pushIf('叠加图', result.overlay_image)
  ;(result.image_gallery || []).forEach((item) => {
    if (isRenderableImage(item.image) && item.image) {
      items.push({ label: item.label, image: item.image })
    }
  })
  return items
})

const loadTask = async (taskId: string) => {
  loading.value = true
  try {
    task.value = await fetchTask(taskId)
    pageError.value = ''
  } catch (error) {
    pageError.value = '任务详情加载失败。'
    console.error(error)
  } finally {
    loading.value = false
  }
}

const removeTask = async () => {
  if (!task.value) return
  if (!window.confirm(`确认删除任务“${task.value.id}”吗？`)) return
  try {
    await deleteTask(task.value.id)
    await router.push('/user-center')
  } catch (error) {
    pageError.value = '删除任务失败，请检查权限或稍后重试。'
    console.error(error)
  }
}

watch(
  () => route.query.taskId,
  async (value) => {
    if (typeof value === 'string' && value) {
      await loadTask(value)
    } else {
      task.value = null
      pageError.value = '未指定任务 ID。'
    }
  },
  { immediate: true },
)

onMounted(async () => {
  if (typeof route.query.taskId === 'string') {
    await loadTask(route.query.taskId)
  }
})
</script>

<template>
  <div class="app-page">
    <section class="page-header">
      <div>
        <div class="eyebrow">任务详情</div>
        <h1>独立任务详情页</h1>
        <p class="page-subtitle">任务详情不再跳回功能页，统一在这里查看参数、进度、日志和结果。</p>
      </div>
      <div class="action-row">
        <RouterLink class="button-ghost" to="/user-center">返回用户中心</RouterLink>
        <button class="button-secondary" :disabled="!task" @click="removeTask">删除任务</button>
      </div>
    </section>

    <section v-if="pageError" class="surface-card page-error">{{ pageError }}</section>
    <section v-else-if="loading" class="surface-card">正在加载任务详情...</section>
    <section v-else-if="task" class="app-page">
      <section class="card-grid two-col">
        <article class="surface-card">
          <div class="eyebrow">基本信息</div>
          <h2 class="section-title">{{ task.model_family }} · {{ task.task_type }}</h2>
          <div class="info-stack">
            <div><small>任务 ID</small><span>{{ task.id }}</span></div>
            <div><small>状态</small><span>{{ task.status }}</span></div>
            <div><small>创建时间</small><span>{{ task.created_at }}</span></div>
            <div><small>完成时间</small><span>{{ task.completed_at || '未完成' }}</span></div>
            <div><small>输入数据</small><span>{{ task.dataset_id }}</span></div>
          </div>
        </article>

        <article class="surface-card">
          <div class="eyebrow">任务参数</div>
          <h2 class="section-title">参数与进度</h2>
          <div class="helper-card">
            <pre class="params-block">{{ JSON.stringify(task.params, null, 2) }}</pre>
          </div>
          <div class="progress-track">
            <div class="progress-fill" :style="{ width: `${task.progress}%` }" />
          </div>
          <p class="muted">当前进度 {{ task.progress }}%</p>
        </article>
      </section>

      <section v-if="metricItems.length" class="surface-card">
        <div class="eyebrow">结果指标</div>
        <div class="metrics-grid">
          <article v-for="metric in metricItems" :key="metric.label" class="metric-card compact">
            <small>{{ metric.label }}</small>
            <strong>{{ metric.value }}</strong>
          </article>
        </div>
      </section>

      <section v-if="task.result?.classification_metrics_table" class="surface-card">
        <div class="eyebrow">精度指标表</div>
        <h3 class="crop-table-title">{{ task.result.classification_metrics_table.title }}</h3>
        <div class="table-shell crop-metrics-shell">
          <table class="crop-doc-table">
            <thead>
              <tr>
                <th v-for="col in task.result.classification_metrics_table.columns" :key="col">{{ col }}</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="(row, idx) in task.result.classification_metrics_table.rows" :key="idx">
                <td>{{ row.category }}</td>
                <td>{{ row.precision }}</td>
                <td>{{ row.recall }}</td>
                <td>{{ row.f1 }}</td>
              </tr>
              <tr class="accuracy-row">
                <td><strong>准确率</strong></td>
                <td>—</td>
                <td>—</td>
                <td><strong>{{ task.result.classification_metrics_table.overall_accuracy }}</strong></td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      <section v-if="imageItems.length" class="surface-card">
        <div class="eyebrow">结果图像</div>
        <div class="result-gallery">
          <figure v-for="item in imageItems" :key="`${item.label}-${item.image}`">
            <figcaption>{{ item.label }}</figcaption>
            <img :src="item.image" :alt="item.label" />
          </figure>
        </div>
      </section>

      <section v-if="task.result?.table_rows?.length" class="surface-card">
        <div class="eyebrow">结果表格</div>
        <div class="table-shell">
          <table>
            <thead>
              <tr>
                <th v-for="(_value, key) in task.result.table_rows[0]" :key="key">{{ key }}</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="(row, index) in task.result.table_rows" :key="index">
                <td v-for="(value, key) in row" :key="key">{{ value }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      <section class="surface-card">
        <div class="eyebrow">下载结果</div>
        <div class="action-row">
          <a
            v-for="item in task.result?.downloads || []"
            :key="item.url"
            class="button-ghost"
            :href="item.url"
            target="_blank"
            rel="noreferrer"
          >
            {{ item.name }}
          </a>
        </div>
      </section>

      <section class="surface-card">
        <div class="eyebrow">任务日志</div>
        <ul class="log-list">
          <li v-for="entry in task.logs" :key="entry">{{ entry }}</li>
        </ul>
      </section>
    </section>
  </div>
</template>

<style scoped>
.section-title {
  margin: 0 0 12px;
  font-family: 'Orbitron', 'Noto Sans SC', sans-serif;
}

.info-stack {
  display: grid;
  gap: 12px;
}

.info-stack small {
  display: block;
  color: var(--text-dim);
  margin-bottom: 4px;
}

.crop-table-title {
  margin: 0 0 12px;
  font-size: 1rem;
  font-weight: 600;
}

.crop-metrics-shell table.crop-doc-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.875rem;
  font-variant-numeric: tabular-nums;
}

.crop-metrics-shell table.crop-doc-table thead tr {
  border-top: 2px solid var(--text-dim, #8b94a8);
  border-bottom: 1px solid var(--text-dim, #8b94a8);
}

.crop-metrics-shell table.crop-doc-table tbody tr:last-child {
  border-bottom: 2px solid var(--text-dim, #8b94a8);
}

.crop-metrics-shell table.crop-doc-table th,
.crop-metrics-shell table.crop-doc-table td {
  padding: 0.45rem 0.65rem;
  text-align: center;
}

.crop-metrics-shell table.crop-doc-table th:first-child,
.crop-metrics-shell table.crop-doc-table td:first-child {
  text-align: left;
}

.params-block {
  margin: 0;
  white-space: pre-wrap;
  word-break: break-word;
}

.page-error {
  color: var(--danger);
}

.log-list {
  margin: 0;
  padding-left: 18px;
  display: grid;
  gap: 8px;
}
</style>
