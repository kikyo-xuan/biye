<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { fetchDashboard, fetchModels } from '../services/api'
import type { DashboardSummary, ModelVersion, TaskRecord } from '../types/api'
import { resolveTaskDetailRoute } from '../utils/taskRouting'

const summary = ref<DashboardSummary | null>(null)
const models = ref<ModelVersion[]>([])
const loadError = ref('')

const featureCards = [
  { title: '影像补全', desc: '基于 AnytimeFormer 补全多时相影像中的缺失区域与无效值。', route: '/image-completion' },
  { title: '时序重建', desc: '按起始时间、结束时间和时间间隔批量生成重建影像。', route: '/temporal-reconstruction' },
  { title: '作物分类', desc: '使用轻量 U-Net 对大豆、水稻、玉米进行像素级分类。', route: '/crop-classification' },
  { title: '植被覆盖指数', desc: '计算 NDVI 与 EVI，输出曲线、统计表和数值矩阵。', route: '/vegetation-index' },
  { title: '盐碱地指数', desc: '计算 NDSI 与 CRSI，输出曲线、统计表和数值矩阵。', route: '/salinity-index' },
]

const availableModels = computed(() =>
  models.value.map((model) => ({
    family: model.family,
    title:
      model.family === 'AnytimeFormer'
        ? '影像补全 / 时序重建'
        : model.family === 'CropClassification'
        ? '作物分类'
        : model.family === 'VegetationIndex'
        ? '植被覆盖指数'
        : '盐碱地指数',
    summary: model.summary,
    environment: model.environment,
  })),
)

const recentTasks = computed(() => (summary.value?.recent_tasks ?? []).slice(0, 5))
const recentResults = computed(() => recentTasks.value.filter((task) => task.status === 'completed' && task.result))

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

const loadSummary = async () => {
  try {
    const [dashboardData, modelData] = await Promise.all([fetchDashboard(), fetchModels()])
    summary.value = dashboardData
    models.value = modelData
    loadError.value = ''
  } catch (error) {
    loadError.value = '总览数据加载失败，请检查后端服务。'
    console.error(error)
  }
}

onMounted(loadSummary)
</script>

<template>
  <div class="app-page dashboard-page">
    <section class="hero-card dashboard-banner">
      <div>
        <div class="eyebrow">智慧农业遥感分析平台</div>
        <h1>研究区遥感分析总览</h1>
        <p class="page-subtitle">
          当前平台围绕项目研究区提供影像补全、时序重建、作物分类、植被覆盖指数和盐碱地指数分析能力。
        </p>
      </div>
      <div class="action-row">
        <RouterLink class="button-ghost" to="/upload">数据接入</RouterLink>
        <RouterLink class="button-secondary" to="/user-center">用户中心</RouterLink>
      </div>
    </section>

    <section v-if="loadError" class="surface-card page-error">{{ loadError }}</section>

    <section class="surface-card region-overview">
      <div class="page-header">
        <div>
          <div class="eyebrow">研究区概览</div>
          <h2 class="section-title">{{ summary?.region_name ?? '项目研究区' }}</h2>
        </div>
      </div>

      <p class="muted region-copy">
        {{ summary?.headline ?? '当前平台围绕研究区提供数据接入、任务执行与结果查看能力。' }}
      </p>

      <div v-if="summary?.cards?.length" class="overview-facts">
        <div v-for="card in summary.cards" :key="card.label" class="overview-fact">
          <span>{{ card.label }}</span>
          <strong>{{ card.value }}</strong>
          <small>{{ card.delta }}</small>
        </div>
      </div>

      <p class="muted region-note">
        研究区边界上传入口继续保留，用于数据接入与后续处理；首页不再展示示意地图，避免和真实边界自动定位能力混淆。
      </p>
    </section>

    <section class="card-grid">
      <div class="page-header">
        <div>
          <div class="eyebrow">功能介绍</div>
          <h2 class="section-title">平台能力</h2>
        </div>
      </div>
      <div class="card-grid feature-grid">
        <article v-for="item in featureCards" :key="item.title" class="surface-card feature-card">
          <strong>{{ item.title }}</strong>
          <p class="muted">{{ item.desc }}</p>
          <RouterLink class="button-ghost" :to="item.route">进入功能</RouterLink>
        </article>
      </div>
    </section>

    <section class="card-grid two-col">
      <article v-for="item in availableModels" :key="item.family" class="surface-card">
        <div class="action-row">
          <div class="eyebrow">{{ item.family }}</div>
          <span class="tag success">可执行</span>
        </div>
        <h2 class="section-title">{{ item.title }}</h2>
        <p class="muted">{{ item.summary }}</p>
        <span class="muted">{{ item.environment }}</span>
      </article>
    </section>

    <section class="surface-card">
      <div class="page-header">
        <div>
          <div class="eyebrow">近期任务</div>
          <h2 class="section-title">最近任务状态</h2>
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
              <th>进度</th>
              <th>详情</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="task in recentTasks" :key="task.id">
              <td>{{ task.id }}</td>
              <td>{{ task.model_family }}</td>
              <td>{{ task.task_type }}</td>
              <td><span class="tag" :class="statusClass(task.status)">{{ statusText(task.status) }}</span></td>
              <td>
                <div class="progress-track">
                  <div class="progress-fill" :style="{ width: `${task.progress}%` }" />
                </div>
              </td>
              <td><RouterLink class="button-ghost compact-link" :to="resolveTaskDetailRoute(task)">查看详情</RouterLink></td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>

    <section class="surface-card">
      <div class="page-header">
        <div>
          <div class="eyebrow">最近结果</div>
          <h2 class="section-title">结果入口</h2>
        </div>
      </div>
      <div class="result-list">
        <article v-for="task in recentResults" :key="task.id" class="result-item">
          <div>
            <strong>{{ task.model_family }} · {{ task.task_type }}</strong>
            <p>{{ task.result?.headline }}</p>
            <span class="muted">{{ task.completed_at || task.updated_at }}</span>
          </div>
          <RouterLink class="button-ghost" :to="resolveTaskDetailRoute(task)">查看结果</RouterLink>
        </article>
      </div>
    </section>
  </div>
</template>

<style scoped>
.dashboard-page {
  gap: 20px;
}

.dashboard-banner {
  padding: 24px 28px;
  display: flex;
  justify-content: space-between;
  gap: 20px;
  align-items: flex-end;
}

.region-overview {
  padding: 22px 24px;
}

.region-copy,
.region-note {
  margin: 0;
}

.region-note {
  margin-top: 14px;
}

.overview-facts {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 14px;
  margin-top: 18px;
}

.overview-fact {
  display: grid;
  gap: 6px;
  padding: 14px 0;
  border-top: 1px solid rgba(95, 167, 255, 0.12);
}

.overview-fact span,
.overview-fact small {
  color: var(--text-dim);
}

.overview-fact strong {
  font-size: 28px;
  line-height: 1;
}

.feature-grid {
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
}

.feature-card {
  display: grid;
  gap: 12px;
}

.feature-card strong,
.section-title {
  margin: 0;
  font-family: 'Orbitron', 'Noto Sans SC', sans-serif;
}

.page-error {
  color: var(--danger);
}

.compact-link {
  min-height: 36px;
  padding-inline: 12px;
}

.result-list {
  display: grid;
  gap: 12px;
}

.result-item {
  display: flex;
  justify-content: space-between;
  gap: 16px;
  align-items: center;
  padding: 14px 16px;
  border-radius: 18px;
  border: 1px solid rgba(95, 167, 255, 0.1);
  background: rgba(255, 255, 255, 0.03);
}

.result-item p {
  margin: 6px 0;
}

@media (max-width: 980px) {
  .dashboard-banner,
  .result-item {
    flex-direction: column;
    align-items: flex-start;
  }
}
</style>
