<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { fetchData, fetchHealth, fetchSystemOverview, fetchTasks } from '../services/api'
import type { HealthStatus, SystemOverview, TaskRecord } from '../types/api'
import { resolveTaskDetailRoute } from '../utils/taskRouting'

const overview = ref<SystemOverview | null>(null)
const health = ref<HealthStatus | null>(null)
const tasks = ref<TaskRecord[]>([])
const dataCount = ref(0)
const pageError = ref('')
const loading = ref(true)

const serviceCards = computed(() => [
  {
    label: '后端服务',
    value: loading.value ? '检测中' : health.value?.backend.ready ? '正常' : '异常',
    hint: loading.value ? '正在读取服务状态...' : `类型：${health.value?.backend.service ?? 'fastapi'}`,
    tone: loading.value ? 'neutral' : health.value?.backend.ready ? 'success' : 'danger',
  },
  {
    label: '前端构建',
    value: loading.value ? '检测中' : health.value?.frontend.index_ready ? '已构建' : '待构建',
    hint: loading.value ? '正在检查前端静态资源...' : health.value?.frontend.exists ? 'dist 目录存在' : 'dist 目录缺失',
    tone: loading.value ? 'neutral' : health.value?.frontend.index_ready ? 'success' : 'warning',
  },
  {
    label: '上传目录',
    value: loading.value ? '检测中' : health.value?.storage.upload_dir_exists ? '可写' : '缺失',
    hint: loading.value ? '正在检查上传目录...' : health.value?.storage.upload_dir ?? '未检测',
    tone: loading.value ? 'neutral' : health.value?.storage.upload_dir_exists ? 'success' : 'warning',
  },
  {
    label: '结果目录',
    value: loading.value ? '检测中' : health.value?.storage.results_dir_exists ? '可用' : '缺失',
    hint: loading.value ? '正在检查结果目录...' : health.value?.storage.results_dir ?? '未检测',
    tone: loading.value ? 'neutral' : health.value?.storage.results_dir_exists ? 'success' : 'warning',
  },
])

const runtimeNotes = computed(() => {
  const notes = [
    '当前系统保留 AnytimeFormer 负责影像补全与时序重建，作物分类使用轻量 U-Net，植被/盐碱指数由内置公式服务计算。',
    '普通用户不能访问本页；管理员可查看全局账户、全局数据和全部任务。',
    '若后续客户确认 597/517 的最终命名或准备好真实推理影像，可直接从数据中心切换输入，不需要再改页面结构。',
  ]
  if (overview.value?.bootstrap_warning) {
    notes.push(`演示数据初始化提示：${overview.value.bootstrap_warning}`)
  }
  return notes
})

const statusClass = (status: TaskRecord['status']) => {
  if (status === 'completed') return 'success'
  if (status === 'failed') return 'danger'
  if (status === 'running') return 'warning'
  return ''
}

const statusText = (status: TaskRecord['status']) => {
  if (status === 'completed') return '已完成'
  if (status === 'failed') return '失败'
  if (status === 'running') return '运行中'
  return '排队中'
}

const detailRoute = (task: TaskRecord) => resolveTaskDetailRoute(task)

const modelTitle = (family: string) =>
  family === 'AnytimeFormer'
    ? 'AnytimeFormer 模型资源'
    : family === 'CropClassification'
    ? 'U-Net 作物分类资源'
    : family === 'VegetationIndex'
    ? '植被覆盖指数资源'
    : '盐碱地指数资源'
const modelSummary = (family: string) =>
  family === 'AnytimeFormer'
    ? '用于影像补全和按时间区间批量重建遥感影像。'
    : family === 'CropClassification'
    ? '用于大豆、水稻、玉米三类像素级分类。'
    : family === 'VegetationIndex'
    ? '用于 NDVI / EVI 计算。'
    : '用于 NDSI / CRSI 计算。'
const datasetLabel = (family: string) =>
  family === 'AnytimeFormer'
    ? '标准时序遥感数据'
    : family === 'CropClassification'
    ? 'GeoTIFF 栅格影像与标签'
    : 'GeoTIFF / 派生结果目录'
const lastLog = (task: TaskRecord) => task.error_message ?? task.logs[task.logs.length - 1] ?? '暂无日志'
const displayAccountName = (displayName: string | undefined, username: string) => {
  if (!displayName || /^\?+$/.test(displayName)) return username
  return displayName
}

onMounted(async () => {
  loading.value = true
  try {
    const [nextOverview, nextHealth, nextTasks, nextData] = await Promise.all([
      fetchSystemOverview(),
      fetchHealth(),
      fetchTasks(),
      fetchData(),
    ])
    overview.value = nextOverview
    health.value = nextHealth
    tasks.value = nextTasks
    dataCount.value = nextData.length
    pageError.value = ''
  } catch (error) {
    pageError.value = '系统配置数据加载失败，请检查后端服务或稍后刷新。'
    console.error(error)
  } finally {
    loading.value = false
  }
})
</script>

<template>
  <div class="app-page">
    <section class="page-header">
      <div>
        <div class="eyebrow">系统总览</div>
        <h1>系统配置中心</h1>
        <p class="page-subtitle">查看服务健康状态、模型资产、样例路径、运行环境和最近任务情况。</p>
      </div>
    </section>

    <section class="card-grid four-col">
      <article v-for="card in serviceCards" :key="card.label" class="surface-card metric-card service-card">
        <div class="action-row">
          <small>{{ card.label }}</small>
          <span class="tag" :class="card.tone">{{ card.value }}</span>
        </div>
        <strong>{{ card.value }}</strong>
        <span class="metric-hint">{{ card.hint }}</span>
      </article>
    </section>

    <section v-if="pageError" class="surface-card page-error">
      {{ pageError }}
    </section>

    <section class="card-grid two-col">
      <article class="surface-card info-card">
        <div class="eyebrow">账号配置</div>
        <h2>账号与 SQLite 库</h2>
        <p>
          {{
            loading
              ? '正在读取账号配置...'
              : overview?.auth_store
                ? `${overview.auth_store.backend} · ${overview.auth_store.relative_path ?? '（自定义路径）'}`
                : overview?.auth_config_path ?? '—'
          }}
        </p>
        <div class="account-list">
          <template v-if="loading">
            <article v-for="index in 2" :key="`account-loading-${index}`" class="is-loading">
              <strong>正在读取账号...</strong>
              <span>请稍候</span>
            </article>
          </template>
          <article v-else v-for="item in overview?.accounts ?? []" :key="item.username">
            <strong>{{ displayAccountName(item.display_name, item.username) }}</strong>
            <span>{{ item.username }} · {{ item.role === 'admin' ? '管理员' : '普通用户' }}</span>
          </article>
        </div>
      </article>

      <article class="surface-card info-card">
        <div class="eyebrow">运行说明</div>
        <h2>当前系统说明</h2>
        <ul class="note-list">
          <li v-for="note in runtimeNotes" :key="note">{{ note }}</li>
        </ul>
      </article>
    </section>

    <section class="card-grid two-col">
      <template v-if="loading">
        <article v-for="family in ['AnytimeFormer', 'CropClassification', 'VegetationIndex', 'SalinityIndex']" :key="family" class="surface-card model-card is-loading">
          <div class="action-row">
            <span class="tag neutral">{{ family }}</span>
            <span class="tag neutral">检测中</span>
          </div>
          <h2>{{ modelTitle(family) }}</h2>
          <p>正在读取模型资源信息...</p>
        </article>
      </template>
      <article v-else v-for="model in overview?.models ?? []" :key="model.family" class="surface-card model-card">
        <div class="action-row">
          <span class="tag success">{{ model.family }}</span>
          <span class="tag" :class="model.runtime_probe.ready ? 'success' : 'warning'">
            {{ model.runtime_probe.ready ? '环境已就绪' : '环境待修复' }}
          </span>
        </div>
        <h2>{{ modelTitle(model.family) }}</h2>
        <p>{{ modelSummary(model.family) }}</p>

        <div class="info-stack">
          <div>
            <small>模型仓库路径</small>
            <span>{{ model.repo_path || '未记录' }}</span>
          </div>
          <div>
            <small>模型来源</small>
            <a :href="model.official_repo" target="_blank" rel="noreferrer">{{ model.official_repo }}</a>
          </div>
          <div>
            <small>论文</small>
            <span>{{ model.paper }}</span>
          </div>
          <div>
            <small>权重路径</small>
            <span>{{ model.weight_path }}</span>
          </div>
          <div>
            <small>设备策略</small>
            <span>{{ model.device_strategy }}</span>
          </div>
          <div>
            <small>运行探测</small>
            <span>
              设备 {{ model.runtime_probe.device ?? 'cpu' }} · CUDA
              {{ model.runtime_probe.cuda_available ? '可用' : '不可用' }}
            </span>
          </div>
          <div>
            <small>解释器</small>
            <span>{{ model.runtime_probe.python_path ?? '未检测到解释器' }}</span>
          </div>
          <div>
            <small>推荐数据</small>
            <span>{{ datasetLabel(model.family) }}</span>
          </div>
          <div>
            <small>本地示例数据</small>
            <span>{{ model.local_demo_dataset.description }}</span>
          </div>
          <div>
            <small>输入格式</small>
            <span>{{ model.input_format }}</span>
          </div>
          <div>
            <small>输出格式</small>
            <span>{{ model.output_format }}</span>
          </div>
          <div v-if="model.runtime_probe.error">
            <small>诊断提示</small>
            <span>{{ model.runtime_probe.error }}</span>
          </div>
        </div>

        <div class="path-list">
          <strong>本地样例路径</strong>
          <code v-for="path in model.local_demo_dataset.paths" :key="path">{{ path }}</code>
        </div>
      </article>
    </section>

    <section class="surface-card">
      <div class="page-header">
        <div>
          <div class="eyebrow">运行日志</div>
          <h2 class="section-title">最近任务</h2>
        </div>
        <span class="tag success">全局数据 {{ dataCount }}</span>
      </div>

      <div class="log-list">
        <template v-if="loading">
          <article v-for="index in 3" :key="`task-loading-${index}`" class="log-item is-loading">
            <div class="log-main">
              <strong>正在读取任务...</strong>
              <p>请稍候</p>
              <span class="meta-line">加载中</span>
            </div>
            <span class="tag neutral">检测中</span>
          </article>
        </template>
        <article v-else v-for="task in tasks.slice(0, 6)" :key="task.id" class="log-item">
          <div class="log-main">
            <strong>{{ task.model_family }} · {{ task.task_type }}</strong>
            <p>{{ lastLog(task) }}</p>
            <span class="meta-line">
              创建于 {{ task.created_at }}<template v-if="task.completed_at"> · 完成于 {{ task.completed_at }}</template>
            </span>
            <RouterLink class="detail-link" :to="detailRoute(task)">查看详情</RouterLink>
          </div>
          <span class="tag" :class="statusClass(task.status)">
            {{ statusText(task.status) }}
          </span>
        </article>
      </div>
    </section>
  </div>
</template>

<style scoped>
.four-col {
  grid-template-columns: repeat(4, minmax(0, 1fr));
}

.service-card strong,
.section-title,
.info-card h2,
.model-card h2 {
  margin: 12px 0 8px;
  font-family: 'Orbitron', 'Noto Sans SC', sans-serif;
}

.metric-hint,
.info-card p,
.model-card p,
.meta-line {
  color: var(--text-soft);
}

.page-error {
  color: #ff8b8b;
}

.is-loading {
  opacity: 0.72;
}

.tag.neutral {
  color: #b9d0e6;
  background: rgba(123, 176, 255, 0.12);
}

.account-list,
.info-stack,
.log-list {
  display: grid;
  gap: 12px;
}

.account-list {
  margin-top: 18px;
}

.account-list article,
.path-list,
.log-item {
  padding: 14px 16px;
  border-radius: 18px;
  border: 1px solid rgba(123, 176, 255, 0.12);
  background: rgba(255, 255, 255, 0.04);
}

.account-list strong,
.account-list span,
.meta-line {
  display: block;
}

.account-list span {
  margin-top: 4px;
}

.note-list {
  margin: 18px 0 0;
  padding-left: 18px;
  color: var(--text-soft);
}

.note-list li + li {
  margin-top: 10px;
}

.info-stack {
  margin-top: 18px;
}

.info-stack small,
.info-stack span,
.info-stack a {
  display: block;
}

.info-stack small {
  color: var(--text-dim);
  text-transform: uppercase;
  letter-spacing: 0.06em;
}

.info-stack span,
.info-stack a {
  margin-top: 6px;
  color: var(--text-soft);
  word-break: break-all;
}

.info-stack a {
  color: var(--accent-cyan);
}

.path-list {
  margin-top: 18px;
  display: grid;
  gap: 10px;
}

.path-list strong {
  display: block;
}

.path-list code {
  padding: 10px 12px;
  border-radius: 12px;
  background: rgba(4, 13, 24, 0.82);
  border: 1px solid rgba(123, 176, 255, 0.12);
  color: #d8edff;
  word-break: break-all;
}

.log-item {
  display: flex;
  justify-content: space-between;
  gap: 16px;
  align-items: flex-start;
}

.log-main p {
  margin: 6px 0 0;
  color: var(--text-soft);
}

.meta-line {
  margin-top: 10px;
}

.detail-link {
  display: inline-block;
  margin-top: 10px;
  color: var(--accent-cyan);
}

@media (max-width: 1180px) {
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
