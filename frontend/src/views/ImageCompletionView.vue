<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, reactive, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import ModuleValidationPanel from '../components/ModuleValidationPanel.vue'
import { createTask, fetchModels, fetchTask, fetchTasks, fetchUploads } from '../services/api'
import type { ModelVersion, TaskRecord, UploadRecord } from '../types/api'
import { buildModuleValidationSummary, createRuleValidationItem, createValidationItem } from '../utils/moduleValidation'

const route = useRoute()
const router = useRouter()
const uploads = ref<UploadRecord[]>([])
const models = ref<ModelVersion[]>([])
const task = ref<TaskRecord | null>(null)
const submitting = ref(false)
const feedbackMessage = ref('')
const feedbackTone = ref<'warning' | 'danger' | 'success'>('warning')
const form = reactive({
  dataset_id: '',
  model_version_id: '',
  device_preference: 'auto',
})

let timer: number | undefined

const deviceOptions = [
  { value: 'auto', label: '自动' },
  { value: 'cpu', label: '仅 CPU' },
  { value: 'gpu', label: '优先 GPU' },
]

const filteredUploads = computed(() =>
  uploads.value.filter(
    (item) =>
      item.upload_type === 'sentinel_timeseries' &&
      item.metadata?.supports_completion !== false &&
      (item.metadata?.compatible_modules || []).includes('影像补全'),
  ),
)
const filteredModels = computed(() => models.value.filter((item) => item.family === 'AnytimeFormer'))
const selectedUpload = computed(() => filteredUploads.value.find((item) => item.id === form.dataset_id) ?? null)
const validationSummary = computed(() =>
  buildModuleValidationSummary({
    moduleName: '影像补全',
    upload: selectedUpload.value,
    extraItems: selectedUpload.value
      ? [
          createRuleValidationItem(
            '补全能力',
            selectedUpload.value.metadata?.supports_completion !== false,
            '当前数据已启用影像补全能力。',
            '当前数据未启用影像补全能力，请更换数据。',
          ),
          createValidationItem(
            '参考影像',
            selectedUpload.value.metadata?.target_reference_available
              ? '当前样本包含真实参考影像，可在结果页辅助比对补全效果。'
              : '当前样本不包含真实参考影像，结果页主要展示补全前后对比与变化图。',
            selectedUpload.value.metadata?.target_reference_available ? 'success' : 'warning',
          ),
        ]
      : [],
  }),
)
const submitDisabled = computed(
  () => submitting.value || !form.dataset_id || !form.model_version_id || !validationSummary.value.canSubmit,
)
const showCompleted = computed(() => task.value?.status === 'completed' && task.value?.result)
const showRunning = computed(() => task.value?.status === 'queued' || task.value?.status === 'running')
const showFailed = computed(() => task.value?.status === 'failed')

const stopPolling = () => {
  if (timer) {
    window.clearInterval(timer)
    timer = undefined
  }
}

const syncFormWithTask = (nextTask: TaskRecord) => {
  form.dataset_id = nextTask.dataset_id
  form.model_version_id = nextTask.model_version_id
  if (['auto', 'cpu', 'gpu'].includes(nextTask.params?.device_preference)) {
    form.device_preference = nextTask.params.device_preference
  }
}

const pollTask = (taskId: string) => {
  stopPolling()
  timer = window.setInterval(async () => {
    const nextTask = await fetchTask(taskId)
    task.value = nextTask
    if (nextTask.status === 'completed' || nextTask.status === 'failed') {
      stopPolling()
    }
  }, 2000)
}

const loadTaskDetail = async (taskId: string) => {
  const nextTask = await fetchTask(taskId)
  task.value = nextTask
  syncFormWithTask(nextTask)
  if (nextTask.status === 'queued' || nextTask.status === 'running') {
    pollTask(taskId)
  } else {
    stopPolling()
  }
}

const loadLatestTask = async () => {
  const recentTasks = await fetchTasks()
  const latest = recentTasks.find((item) => item.model_family === 'AnytimeFormer' && item.task_type === '影像补全')
  if (latest) {
    await loadTaskDetail(latest.id)
  }
}

const loadResources = async () => {
  const [uploadData, modelData] = await Promise.all([fetchUploads(), fetchModels()])
  uploads.value = uploadData
  models.value = modelData
  form.dataset_id ||= filteredUploads.value[0]?.id ?? ''
  if (!filteredUploads.value.some((item) => item.id === form.dataset_id)) {
    form.dataset_id = filteredUploads.value[0]?.id ?? ''
  }
  form.model_version_id ||= filteredModels.value.find((item) => item.default)?.id ?? filteredModels.value[0]?.id ?? ''
  if (!filteredModels.value.some((item) => item.id === form.model_version_id)) {
    form.model_version_id = filteredModels.value.find((item) => item.default)?.id ?? filteredModels.value[0]?.id ?? ''
  }
}

const submit = async () => {
  submitting.value = true
  try {
    const created = await createTask({
      model_family: 'AnytimeFormer',
      model_version_id: form.model_version_id,
      dataset_id: form.dataset_id,
      task_type: '影像补全',
      params: { device_preference: form.device_preference },
    })
    task.value = created
    syncFormWithTask(created)
    feedbackTone.value = 'success'
    feedbackMessage.value = '影像补全任务已提交。'
    pollTask(created.id)
  } catch (error) {
    feedbackTone.value = 'danger'
    feedbackMessage.value = '补全任务提交失败，请检查输入数据。'
    console.error(error)
  } finally {
    submitting.value = false
  }
}

const jumpToModule = async (path: string) => {
  const datasetId = task.value?.result?.source_dataset_id
  if (!datasetId) return
  await router.push({ path, query: { datasetId, sourceTaskId: task.value?.id } })
}

watch(
  () => route.query.taskId,
  async (value) => {
    if (typeof value === 'string' && value) {
      await loadTaskDetail(value)
      return
    }
    await loadLatestTask()
  },
  { immediate: true },
)

onMounted(loadResources)
onBeforeUnmount(stopPolling)
</script>

<template>
  <div class="app-page model-page">
    <section class="page-header">
      <div>
        <div class="eyebrow">AnytimeFormer</div>
        <h1>影像补全</h1>
        <p class="page-subtitle">用于补全时序影像中的缺失、云遮挡或无效区域，结果可直接进入植被覆盖指数和盐碱地指数分析。</p>
      </div>
    </section>

    <section class="split-layout model-layout">
      <section class="surface-card form-panel">
        <div class="panel-title">补全任务参数</div>
        <div class="form-grid">
          <div class="form-field">
            <label>输入数据</label>
            <select v-model="form.dataset_id">
              <option v-for="upload in filteredUploads" :key="upload.id" :value="upload.id">{{ upload.filename }}</option>
            </select>
          </div>
          <div class="form-field">
            <label>模型版本</label>
            <select v-model="form.model_version_id">
              <option v-for="model in filteredModels" :key="model.id" :value="model.id">{{ model.version }}</option>
            </select>
          </div>
          <div class="form-field">
            <label>执行设备</label>
            <select v-model="form.device_preference">
              <option v-for="item in deviceOptions" :key="item.value" :value="item.value">{{ item.label }}</option>
            </select>
          </div>
        </div>
        <ModuleValidationPanel :summary="validationSummary" />
        <div v-if="selectedUpload" class="dataset-note">
          <strong>当前样本说明</strong>
          <p>{{ selectedUpload.metadata?.dataset_summary || '当前样本未提供额外说明。' }}</p>
          <p class="muted">{{ selectedUpload.metadata?.runtime_hint }}</p>
        </div>
        <div class="action-row form-actions">
          <button class="button-primary" :disabled="submitDisabled" @click="submit">{{ submitting ? '启动中...' : '启动补全任务' }}</button>
          <RouterLink class="button-ghost" to="/upload">去数据接入</RouterLink>
        </div>
        <p v-if="feedbackMessage" class="inline-feedback" :class="feedbackTone">{{ feedbackMessage }}</p>
      </section>

      <section class="surface-card result-panel">
        <template v-if="!task">
          <div class="empty-state">
            <strong>等待影像补全任务启动</strong>
            <p>这里会显示补全前、补全后、差异图和时序面板。</p>
          </div>
        </template>

        <template v-else-if="showRunning">
          <div class="run-card">
            <div>
              <div class="eyebrow">任务执行中</div>
              <h2>正在生成影像补全结果</h2>
              <p class="muted">任务 {{ task.id }}</p>
            </div>
            <div class="run-percent">{{ task.progress }}%</div>
          </div>
        </template>

        <template v-else-if="showFailed">
          <div class="empty-state">
            <strong>补全任务执行失败</strong>
            <p>{{ task.error_message || task.logs[task.logs.length - 1] }}</p>
          </div>
        </template>

        <template v-else-if="showCompleted && task.result">
          <div class="result-head">
            <div>
              <div class="eyebrow">任务结果</div>
              <h2>{{ task.result.headline }}</h2>
              <p class="muted">{{ task.result.output_time_label }}</p>
            </div>
          </div>

          <div class="metrics-grid">
            <article v-for="metric in task.result.metrics" :key="metric.label" class="metric-card compact">
              <small>{{ metric.label }}</small>
              <strong>{{ metric.value }}</strong>
            </article>
          </div>

          <div class="result-gallery">
            <figure v-if="task.result.before_image">
              <figcaption>补全前</figcaption>
              <img :src="task.result.before_image" alt="补全前" />
            </figure>
            <figure v-if="task.result.after_image">
              <figcaption>补全后</figcaption>
              <img :src="task.result.after_image" alt="补全后" />
            </figure>
            <figure v-if="task.result.difference_image">
              <figcaption>补全变化图</figcaption>
              <img :src="task.result.difference_image" alt="补全变化图" />
            </figure>
          </div>

          <figure v-if="task.result.timeseries_panel" class="panel-preview">
            <figcaption>输入时序概览</figcaption>
            <img :src="task.result.timeseries_panel" alt="输入时序概览" />
          </figure>

          <div class="helper-card">
            <strong>时间语义</strong>
            <p>{{ task.result.input_time_range || '未提供时间范围' }}</p>
            <p class="muted">{{ task.result.date_note }}</p>
          </div>

          <div class="action-row">
            <button class="button-primary" :disabled="!task.result.source_dataset_id" @click="jumpToModule('/vegetation-index')">用于植被覆盖指数</button>
            <button class="button-ghost" :disabled="!task.result.source_dataset_id" @click="jumpToModule('/salinity-index')">用于盐碱地指数</button>
          </div>

          <div class="download-row">
            <a v-for="item in task.result.downloads" :key="item.url" class="button-ghost" :href="item.url" target="_blank" rel="noreferrer">{{ item.name }}</a>
          </div>
        </template>
      </section>
    </section>
  </div>
</template>
