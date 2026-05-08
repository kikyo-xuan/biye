<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { useRouter } from 'vue-router'
import { deleteData, deleteTask, fetchData, fetchTasks, fetchUserCenterSummary } from '../services/api'
import type { TaskRecord, UploadRecord, UserCenterSummary } from '../types/api'

const router = useRouter()
const summary = ref<UserCenterSummary | null>(null)
const tasks = ref<TaskRecord[]>([])
const dataItems = ref<UploadRecord[]>([])
const loading = ref(true)
const pageError = ref('')

const visibleTasks = computed(() => tasks.value)
const visibleData = computed(() => dataItems.value)

const statusText = (status: TaskRecord['status']) => {
  if (status === 'completed') return '已完成'
  if (status === 'running') return '运行中'
  if (status === 'failed') return '失败'
  return '排队中'
}

const statusClass = (status: TaskRecord['status']) => {
  if (status === 'completed') return 'success'
  if (status === 'running') return 'warning'
  if (status === 'failed') return 'danger'
  return ''
}

const refreshPage = async () => {
  loading.value = true
  try {
    const [nextSummary, nextTasks, nextData] = await Promise.all([fetchUserCenterSummary(), fetchTasks(), fetchData()])
    summary.value = nextSummary
    tasks.value = nextTasks
    dataItems.value = nextData
    pageError.value = ''
  } catch (error) {
    pageError.value = '用户中心加载失败，请稍后刷新。'
    console.error(error)
  } finally {
    loading.value = false
  }
}

const openTaskDetail = (taskId: string) => {
  router.push({ path: '/task-detail', query: { taskId } })
}

const removeTask = async (task: TaskRecord) => {
  if (!window.confirm(`确认删除任务“${task.id}”吗？`)) return
  try {
    await deleteTask(task.id)
    await refreshPage()
  } catch (error) {
    pageError.value = '删除任务失败，请检查权限或稍后重试。'
    console.error(error)
  }
}

const removeDataItem = async (item: UploadRecord) => {
  if (!window.confirm(`确认删除数据“${item.filename}”吗？`)) return
  try {
    await deleteData(item.id)
    await refreshPage()
  } catch (error) {
    pageError.value = '删除数据失败，请检查权限或稍后重试。'
    console.error(error)
  }
}

onMounted(refreshPage)
</script>

<template>
  <div class="app-page">
    <section class="page-header">
      <div>
        <div class="eyebrow">用户中心</div>
        <h1>我的数据与我的任务</h1>
        <p class="page-subtitle">任务详情在本页和独立详情页查看，不再跳回功能页面；普通用户仅可操作自己的数据和任务。</p>
      </div>
      <button class="button-ghost" @click="refreshPage">刷新</button>
    </section>

    <section v-if="pageError" class="surface-card page-error">{{ pageError }}</section>

    <section class="card-grid four-col" v-if="summary">
      <article class="surface-card metric-card">
        <small>当前账号</small>
        <strong>{{ summary.username }}</strong>
        <span class="muted">{{ summary.role === 'admin' ? '管理员' : '普通用户' }}</span>
      </article>
      <article class="surface-card metric-card">
        <small>我的数据</small>
        <strong>{{ summary.data_total }}</strong>
        <span class="muted">当前账号可见</span>
      </article>
      <article class="surface-card metric-card">
        <small>我的任务</small>
        <strong>{{ summary.task_total }}</strong>
        <span class="muted">完成 {{ summary.completed_tasks }} / 失败 {{ summary.failed_tasks }}</span>
      </article>
      <article class="surface-card metric-card">
        <small>最近状态</small>
        <strong>{{ loading ? '加载中' : '已同步' }}</strong>
        <span class="muted">支持删除任务与下载结果</span>
      </article>
    </section>

    <section class="card-grid two-col">
      <article class="surface-card">
        <div class="page-header">
          <div>
            <div class="eyebrow">我的数据</div>
            <h2 class="section-title">数据列表</h2>
          </div>
        </div>
        <div class="table-shell">
          <table>
            <thead>
              <tr>
                <th>文件名</th>
                <th>类型</th>
                <th>可用模块</th>
                <th>状态</th>
                <th>操作</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="item in visibleData" :key="item.id">
                <td>{{ item.filename }}</td>
                <td>{{ item.upload_type }}</td>
                <td>{{ item.metadata?.compatible_modules?.join('、') || '待判定' }}</td>
                <td><span class="tag" :class="item.status === 'ready' ? 'success' : 'warning'">{{ item.status === 'ready' ? '可用' : '需确认' }}</span></td>
                <td><button class="button-ghost compact-button" @click="removeDataItem(item)">删除</button></td>
              </tr>
            </tbody>
          </table>
        </div>
      </article>

      <article class="surface-card">
        <div class="page-header">
          <div>
            <div class="eyebrow">我的任务</div>
            <h2 class="section-title">任务列表</h2>
          </div>
        </div>
        <div class="table-shell">
          <table>
            <thead>
              <tr>
                <th>任务 ID</th>
                <th>模块</th>
                <th>类型</th>
                <th>状态</th>
                <th>操作</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="task in visibleTasks" :key="task.id">
                <td>{{ task.id }}</td>
                <td>{{ task.model_family }}</td>
                <td>{{ task.task_type }}</td>
                <td><span class="tag" :class="statusClass(task.status)">{{ statusText(task.status) }}</span></td>
                <td class="action-cell">
                  <button class="button-ghost compact-button" @click="openTaskDetail(task.id)">详情</button>
                  <button class="button-ghost compact-button" @click="removeTask(task)">删除</button>
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </article>
    </section>
  </div>
</template>

<style scoped>
.four-col {
  grid-template-columns: repeat(4, minmax(0, 1fr));
}

.section-title {
  margin: 0;
  font-family: 'Orbitron', 'Noto Sans SC', sans-serif;
}

.compact-button {
  min-height: 36px;
  padding-inline: 12px;
}

.action-cell {
  display: flex;
  gap: 8px;
  flex-wrap: wrap;
}

.page-error {
  color: var(--danger);
}

@media (max-width: 1080px) {
  .four-col {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}
</style>
