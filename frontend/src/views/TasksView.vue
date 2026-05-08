<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { fetchTasks, retryTask } from '../services/api'
import type { TaskRecord } from '../types/api'
import { resolveTaskDetailRoute } from '../utils/taskRouting'

const tasks = ref<TaskRecord[]>([])
const filter = ref<'all' | TaskRecord['status']>('all')
const loading = ref(false)
const pageMessage = ref('')
let timer: number | undefined

const refresh = async () => {
  loading.value = true
  try {
    tasks.value = await fetchTasks()
    pageMessage.value = ''
  } catch (error) {
    pageMessage.value = '任务列表加载失败，请检查后端服务后重试。'
    console.error(error)
  } finally {
    loading.value = false
  }
}

const retry = async (taskId: string) => {
  await retryTask(taskId)
  await refresh()
}

const filteredTasks = computed(() =>
  tasks.value.filter((task) => filter.value === 'all' || task.status === filter.value),
)

const summaryCards = computed(() => {
  const total = tasks.value.length
  const completed = tasks.value.filter((task) => task.status === 'completed').length
  const running = tasks.value.filter((task) => task.status === 'running').length
  const failed = tasks.value.filter((task) => task.status === 'failed').length
  return [
    { label: '任务总量', value: String(total), hint: '当前平台累计任务' },
    { label: '运行中', value: String(running), hint: '已进入后台执行' },
    { label: '已完成', value: String(completed), hint: '结果已归档可下载' },
    { label: '失败任务', value: String(failed), hint: '支持查看原因与重试' },
  ]
})

const tagClass = (status: TaskRecord['status']) => {
  if (status === 'completed') return 'success'
  if (status === 'running') return 'warning'
  if (status === 'failed') return 'danger'
  return ''
}

const statusText = (status: TaskRecord['status']) => {
  if (status === 'completed') return '已完成'
  if (status === 'running') return '运行中'
  if (status === 'failed') return '失败'
  return '排队中'
}

const detailRoute = (task: TaskRecord) => resolveTaskDetailRoute(task)

const durationText = (task: TaskRecord) => {
  if (!task.duration_seconds && task.duration_seconds !== 0) return '—'
  if (task.duration_seconds < 60) return `${task.duration_seconds} 秒`
  const minutes = Math.floor(task.duration_seconds / 60)
  const seconds = task.duration_seconds % 60
  if (minutes < 60) return `${minutes} 分 ${seconds} 秒`
  const hours = Math.floor(minutes / 60)
  return `${hours} 小时 ${minutes % 60} 分`
}

const lastSummary = (task: TaskRecord) => {
  if (task.status === 'failed') return task.error_message ?? task.logs[task.logs.length - 1] ?? '任务失败'
  if (task.result?.headline) return task.result.headline
  return task.logs[task.logs.length - 1] ?? '等待任务执行'
}

const primaryDownload = (task: TaskRecord) =>
  task.result?.downloads?.find((item) => item.name.includes('结果压缩包')) ?? task.result?.downloads?.[0]

onMounted(refresh)
onMounted(() => {
  timer = window.setInterval(refresh, 4000)
})

onBeforeUnmount(() => {
  if (timer) {
    window.clearInterval(timer)
  }
})
</script>

<template>
  <div class="app-page">
    <section class="page-header">
      <div>
        <div class="eyebrow">Task Center</div>
        <h1>任务中心</h1>
        <p class="page-subtitle">统一查看双模型任务状态、耗时、错误原因、结果归档与失败重试。</p>
      </div>
      <div class="action-row">
        <select v-model="filter" class="inline-select">
          <option value="all">全部状态</option>
          <option value="queued">排队中</option>
          <option value="running">运行中</option>
          <option value="completed">已完成</option>
          <option value="failed">失败</option>
        </select>
        <button class="button-ghost" :disabled="loading" @click="refresh">
          {{ loading ? '刷新中...' : '刷新' }}
        </button>
      </div>
    </section>

    <section class="card-grid four-col">
      <article v-for="card in summaryCards" :key="card.label" class="surface-card metric-card">
        <small>{{ card.label }}</small>
        <strong>{{ card.value }}</strong>
        <span class="metric-hint">{{ card.hint }}</span>
      </article>
    </section>

    <section v-if="pageMessage" class="surface-card inline-message danger">
      {{ pageMessage }}
    </section>

    <section class="surface-card">
      <div class="table-shell">
        <table>
          <thead>
            <tr>
              <th>任务 ID</th>
              <th>模型</th>
              <th>类型</th>
              <th>状态 / 进度</th>
              <th>创建时间</th>
              <th>完成时间</th>
              <th>耗时</th>
              <th>摘要</th>
              <th>操作</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="task in filteredTasks" :key="task.id">
              <td class="mono-cell">{{ task.id }}</td>
              <td>{{ task.model_family }}</td>
              <td>{{ task.task_type }}</td>
              <td class="status-cell">
                <span class="tag" :class="tagClass(task.status)">{{ statusText(task.status) }}</span>
                <div class="progress-track">
                  <div class="progress-fill" :style="{ width: `${task.progress}%` }" />
                </div>
              </td>
              <td>{{ task.created_at }}</td>
              <td>{{ task.completed_at || '—' }}</td>
              <td>{{ durationText(task) }}</td>
              <td class="summary-cell">
                <strong>{{ task.result?.headline ?? (task.status === 'failed' ? '任务失败' : '任务执行中') }}</strong>
                <span>{{ lastSummary(task) }}</span>
              </td>
              <td>
                <div class="table-actions">
                  <RouterLink class="button-ghost small-btn" :to="detailRoute(task)">详情</RouterLink>
                  <a
                    v-if="primaryDownload(task)"
                    class="button-secondary small-btn"
                    :href="primaryDownload(task)?.url"
                    target="_blank"
                    rel="noreferrer"
                  >
                    下载结果
                  </a>
                  <button v-if="task.status === 'failed'" class="button-primary small-btn" @click="retry(task.id)">
                    重试
                  </button>
                </div>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>
  </div>
</template>

<style scoped>
.four-col {
  grid-template-columns: repeat(4, minmax(0, 1fr));
}

.inline-select {
  min-height: 46px;
  padding: 0 14px;
  border-radius: 16px;
  border: 1px solid var(--line);
  background: rgba(4, 13, 24, 0.82);
  color: var(--text-main);
}

.metric-hint {
  color: var(--text-soft);
}

.inline-message {
  color: #ff8b8b;
}

.mono-cell {
  font-family: 'Roboto Mono', 'Consolas', monospace;
  color: #dff5ff;
}

.status-cell {
  min-width: 180px;
}

.summary-cell {
  min-width: 220px;
}

.summary-cell strong,
.summary-cell span {
  display: block;
}

.summary-cell span {
  margin-top: 6px;
  color: var(--text-soft);
}

.table-actions {
  display: flex;
  gap: 8px;
  flex-wrap: wrap;
}

.small-btn {
  min-height: 38px;
}

@media (max-width: 1100px) {
  .four-col {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}

@media (max-width: 720px) {
  .four-col {
    grid-template-columns: 1fr;
  }
}
</style>
