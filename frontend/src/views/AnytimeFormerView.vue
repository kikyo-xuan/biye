<script setup lang="ts">
import { computed, onMounted, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { fetchTask } from '../services/api'
import type { TaskRecord } from '../types/api'
import { isAnytimeCombinedTask, isAnytimeCompletionTask, isAnytimeReconstructionTask, resolveTaskDetailRoute } from '../utils/taskRouting'

const route = useRoute()
const router = useRouter()
const loading = ref(false)
const pageMessage = ref('')
const combinedTask = ref<TaskRecord | null>(null)

const inputTimeline = computed(
  () => combinedTask.value?.result?.input_dates ?? combinedTask.value?.result?.input_sequence ?? combinedTask.value?.result?.timeline ?? [],
)
const completionVisual = computed(
  () => combinedTask.value?.result?.comparison_panel ?? combinedTask.value?.result?.after_image ?? combinedTask.value?.result?.main_image ?? '',
)
const reconstructionVisual = computed(
  () => combinedTask.value?.result?.reconstruction_image ?? combinedTask.value?.result?.secondary_image ?? combinedTask.value?.result?.main_image ?? '',
)

const dateSourceText = (value?: string) => {
  if (value === 'metadata') return '样本时间元数据'
  if (value === 'filename') return '文件名'
  if (value === 'internal_index') return '内部时序索引'
  return '未提供'
}

const routeByTask = async (taskId: string) => {
  loading.value = true
  pageMessage.value = ''
  combinedTask.value = null
  try {
    const task = await fetchTask(taskId)
    if (isAnytimeCompletionTask(task.task_type) || isAnytimeReconstructionTask(task.task_type)) {
      await router.replace(resolveTaskDetailRoute(task))
      return
    }
    if (isAnytimeCombinedTask(task.task_type)) {
      combinedTask.value = task
      pageMessage.value = '这是拆分前的历史组合任务，当前页仅用于兼容查看；新任务请分别使用“影像补全”和“时序重建”入口。'
      return
    }
    pageMessage.value = '当前任务类型无法自动分流，请前往用户中心查看。'
  } catch (error) {
    pageMessage.value = '旧入口任务分流失败，请返回用户中心后重试。'
    console.error(error)
  } finally {
    loading.value = false
  }
}

watch(
  () => route.query.taskId,
  async (value) => {
    if (typeof value === 'string' && value) {
      await routeByTask(value)
      return
    }
    pageMessage.value = 'AnytimeFormer 功能已拆分为“影像补全”和“时序重建”两个独立页面。'
    combinedTask.value = null
    loading.value = false
  },
  { immediate: true },
)

onMounted(() => {
  if (!route.query.taskId) {
    pageMessage.value = 'AnytimeFormer 功能已拆分为“影像补全”和“时序重建”两个独立页面。'
  }
})
</script>

<template>
  <div class="app-page">
    <section class="page-header">
      <div>
        <div class="eyebrow">AnytimeFormer</div>
        <h1>功能已拆分</h1>
        <p class="page-subtitle">为避免把影像补全和目标时刻重建混在一起，系统已将两类任务拆成独立页面。</p>
      </div>
    </section>

    <section class="card-grid two-col">
      <article class="surface-card choice-card">
        <div class="eyebrow">Image Completion</div>
        <h2>影像补全</h2>
        <p>只负责补全缺失区域、展示补全前后对比和补全过程变化图。</p>
        <RouterLink class="button-primary" to="/image-completion">进入影像补全</RouterLink>
      </article>

      <article class="surface-card choice-card">
        <div class="eyebrow">Temporal Reconstruction</div>
        <h2>时序重建</h2>
        <p>只负责根据多时刻输入重建指定目标时刻影像，并展示参考图与差异图（如样本提供）。</p>
        <RouterLink class="button-secondary" to="/temporal-reconstruction">进入时序重建</RouterLink>
      </article>
    </section>

    <section v-if="loading" class="surface-card inline-message">
      正在根据历史任务类型分流到新页面...
    </section>

    <section v-else-if="pageMessage" class="surface-card inline-message">
      {{ pageMessage }}
    </section>

    <section v-if="combinedTask" class="surface-card combined-card">
      <div class="eyebrow">历史兼容任务</div>
      <h2>{{ combinedTask.result?.headline || '补全 + 重建历史任务' }}</h2>
      <p>任务 {{ combinedTask.id }} 同时包含补全和重建产物，属于拆分前的兼容任务。新任务请分别从两个独立入口创建。</p>
      <div class="metrics-grid">
        <article v-for="metric in combinedTask.result?.metrics ?? []" :key="metric.label" class="metric-card compact">
          <small>{{ metric.label }}</small>
          <strong>{{ metric.value }}</strong>
        </article>
      </div>

      <div class="semantic-card">
        <div class="section-headline">时间语义说明</div>
        <div class="semantic-grid">
          <article>
            <small>输入时间范围</small>
            <strong>{{ combinedTask.result?.input_time_range || '未解析' }}</strong>
          </article>
          <article>
            <small>目标时刻</small>
            <strong>{{ combinedTask.result?.target_time || combinedTask.params.target_time || '未指定' }}</strong>
          </article>
          <article>
            <small>当前展示索引</small>
            <strong>{{ combinedTask.result?.display_time_index || '未标注' }}</strong>
          </article>
          <article>
            <small>时间来源</small>
            <strong>{{ dateSourceText(combinedTask.result?.date_source) }}</strong>
          </article>
        </div>
        <p>{{ combinedTask.result?.output_time_label || combinedTask.result?.date_note }}</p>
      </div>

      <div v-if="inputTimeline.length" class="sequence-card">
        <strong>输入时序列表</strong>
        <div class="sequence-tags">
          <span v-for="label in inputTimeline" :key="label">{{ label }}</span>
        </div>
      </div>

      <div class="result-grid">
        <article class="surface-card semantic-pane">
          <div class="eyebrow">Completion</div>
          <h3>影像补全结果</h3>
          <p>这里展示组合任务中的补全结果部分，优先使用补全前后对比图；若历史任务没有细分产物，则回退到主图。</p>
          <div v-if="completionVisual" class="visual-shell">
            <img :src="completionVisual" alt="历史组合任务补全结果" />
          </div>
          <div class="dual-grid">
            <div v-if="combinedTask.result?.before_image" class="visual-shell small">
              <img :src="combinedTask.result.before_image" alt="补全前影像" />
            </div>
            <div v-if="combinedTask.result?.after_image" class="visual-shell small">
              <img :src="combinedTask.result.after_image" alt="补全后影像" />
            </div>
            <div v-if="combinedTask.result?.difference_image && !combinedTask.result?.reference_image" class="visual-shell small">
              <img :src="combinedTask.result.difference_image" alt="补全变化图" />
            </div>
          </div>
        </article>

        <article class="surface-card semantic-pane">
          <div class="eyebrow">Reconstruction</div>
          <h3>时序重建结果</h3>
          <p>这里展示组合任务中的目标时刻重建部分。若历史任务未拆分出单独重建图，则回退到副图或主图展示。</p>
          <div v-if="reconstructionVisual" class="visual-shell">
            <img :src="reconstructionVisual" alt="历史组合任务重建结果" />
          </div>
          <div class="dual-grid">
            <div v-if="combinedTask.result?.reference_image" class="visual-shell small">
              <img :src="combinedTask.result.reference_image" alt="真实参考图" />
            </div>
            <div v-if="combinedTask.result?.difference_image && combinedTask.result?.reference_image" class="visual-shell small">
              <img :src="combinedTask.result.difference_image" alt="重建差异图" />
            </div>
            <div v-if="combinedTask.result?.timeseries_panel" class="visual-shell small">
              <img :src="combinedTask.result.timeseries_panel" alt="输入时序面板" />
            </div>
          </div>
        </article>
      </div>

      <div class="helper-card">
        <strong>历史任务说明</strong>
        <p>该组合任务来自拆分前的旧流程，当前系统仅保留兼容查看。若需要继续做指数分析，请从新的影像补全或时序重建入口重新运行并生成派生数据。</p>
      </div>

      <div class="action-row">
        <a
          v-for="item in combinedTask.result?.downloads ?? []"
          :key="item.url"
          class="button-secondary"
          :href="item.url"
          target="_blank"
          rel="noreferrer"
        >
          {{ item.name }}
        </a>
      </div>

      <div v-if="combinedTask.result?.runtime_note" class="helper-card">
        <strong>运行说明</strong>
        <p>{{ combinedTask.result.runtime_note }}</p>
      </div>

      <details class="log-details">
        <summary>任务日志</summary>
        <ul>
          <li v-for="entry in combinedTask.logs" :key="entry">{{ entry }}</li>
        </ul>
      </details>

      <div class="action-row">
        <RouterLink class="button-primary" to="/image-completion">新建影像补全任务</RouterLink>
        <RouterLink class="button-secondary" to="/temporal-reconstruction">新建时序重建任务</RouterLink>
      </div>
    </section>
  </div>
</template>

<style scoped>
.choice-card,
.combined-card {
  display: grid;
  gap: 14px;
}

.choice-card h2,
.combined-card h2 {
  margin: 0;
  font-family: 'Orbitron', 'Noto Sans SC', sans-serif;
}

.inline-message {
  color: var(--text-soft);
}

.metrics-grid,
.semantic-grid,
.result-grid,
.dual-grid {
  display: grid;
  gap: 12px;
}

.metrics-grid,
.semantic-grid {
  grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
}

.result-grid {
  grid-template-columns: repeat(2, minmax(0, 1fr));
}

.dual-grid {
  grid-template-columns: repeat(2, minmax(0, 1fr));
}

.metric-card.compact,
.semantic-grid article,
.semantic-pane,
.helper-card,
.sequence-card {
  padding: 14px 16px;
  border-radius: 16px;
  border: 1px solid rgba(95, 167, 255, 0.12);
  background: rgba(255, 255, 255, 0.04);
}

.metric-card small,
.semantic-grid small {
  display: block;
  color: var(--text-soft);
}

.metric-card strong,
.semantic-grid strong {
  display: block;
  margin-top: 8px;
  font-size: 24px;
}

.section-headline {
  margin-bottom: 12px;
  font-size: 15px;
  font-weight: 700;
}

.sequence-tags {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  margin-top: 12px;
}

.sequence-tags span {
  padding: 8px 12px;
  border-radius: 999px;
  border: 1px solid rgba(123, 176, 255, 0.16);
  background: rgba(6, 17, 29, 0.72);
}

.visual-shell {
  overflow: hidden;
  border-radius: 18px;
  border: 1px solid rgba(123, 176, 255, 0.12);
  background: rgba(5, 14, 25, 0.82);
}

.visual-shell img {
  display: block;
  width: 100%;
}

.visual-shell.small {
  min-height: 120px;
}

.semantic-pane h3 {
  margin: 6px 0 8px;
  font-family: 'Orbitron', 'Noto Sans SC', sans-serif;
}

.helper-card p,
.semantic-pane p,
.semantic-card p {
  margin: 8px 0 0;
  color: var(--text-soft);
}

.log-details summary {
  cursor: pointer;
}

@media (max-width: 900px) {
  .result-grid,
  .dual-grid {
    grid-template-columns: 1fr;
  }
}
</style>
