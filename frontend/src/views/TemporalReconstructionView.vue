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
  start_date: '2019-02-08',
  end_date: '2019-12-20',
  interval_days: 5,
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
      item.metadata?.supports_reconstruction !== false &&
      (item.metadata?.compatible_modules || []).includes('时序重建'),
  ),
)
const filteredModels = computed(() => models.value.filter((item) => item.family === 'AnytimeFormer'))
const selectedUpload = computed(() => filteredUploads.value.find((item) => item.id === form.dataset_id) ?? null)
const hasValidDateRange = computed(() => {
  if (!form.start_date || !form.end_date) return false
  const start = Date.parse(form.start_date)
  const end = Date.parse(form.end_date)
  if (Number.isNaN(start) || Number.isNaN(end)) return false
  return start <= end
})
const validationSummary = computed(() =>
  buildModuleValidationSummary({
    moduleName: '时序重建',
    upload: selectedUpload.value,
    extraItems: selectedUpload.value
      ? [
          createRuleValidationItem(
            '重建能力',
            selectedUpload.value.metadata?.supports_reconstruction !== false,
            '当前数据已启用时序重建能力。',
            '当前数据未启用时序重建能力，请更换数据。',
          ),
          createRuleValidationItem(
            '时间区间',
            hasValidDateRange.value,
            `重建区间为 ${form.start_date} 至 ${form.end_date}。`,
            '起始时间不能为空，且不能晚于结束时间。',
          ),
          createRuleValidationItem(
            '时间步长',
            Number(form.interval_days) > 0,
            `当前时间间隔为 ${Number(form.interval_days)} 天。`,
            '时间间隔必须大于 0。',
          ),
          createValidationItem(
            '参考影像',
            selectedUpload.value.metadata?.target_reference_available
              ? '当前样本包含真实目标时刻参考影像，可用于重建结果对比。'
              : '当前样本不包含真实目标时刻参考影像，结果页主要展示生成影像与日期序列。',
            selectedUpload.value.metadata?.target_reference_available ? 'success' : 'warning',
          ),
        ]
      : [],
  }),
)
const submitDisabled = computed(
  () =>
    submitting.value ||
    !form.dataset_id ||
    !form.model_version_id ||
    !form.start_date ||
    !form.end_date ||
    Number(form.interval_days) <= 0 ||
    !validationSummary.value.canSubmit,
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
  if (typeof nextTask.params?.start_date === 'string') form.start_date = nextTask.params.start_date
  if (typeof nextTask.params?.end_date === 'string') form.end_date = nextTask.params.end_date
  if (typeof nextTask.params?.interval_days !== 'undefined') form.interval_days = Number(nextTask.params.interval_days)
  if (['auto', 'cpu', 'gpu'].includes(nextTask.params?.device_preference)) form.device_preference = nextTask.params.device_preference
}

const pollTask = (taskId: string) => {
  stopPolling()
  timer = window.setInterval(async () => {
    const nextTask = await fetchTask(taskId)
    task.value = nextTask
    if (nextTask.status === 'completed' || nextTask.status === 'failed') stopPolling()
  }, 2000)
}

const loadTaskDetail = async (taskId: string) => {
  const nextTask = await fetchTask(taskId)
  task.value = nextTask
  syncFormWithTask(nextTask)
  if (nextTask.status === 'queued' || nextTask.status === 'running') pollTask(taskId)
}

const loadLatestTask = async () => {
  const recentTasks = await fetchTasks()
  const latest = recentTasks.find((item) => item.model_family === 'AnytimeFormer' && item.task_type === '时序重建')
  if (latest) await loadTaskDetail(latest.id)
}

const loadResources = async () => {
  const [uploadData, modelData] = await Promise.all([fetchUploads(), fetchModels()])
  uploads.value = uploadData
  models.value = modelData
  form.dataset_id ||= filteredUploads.value.find((item) => item.metadata?.preferred_target_time)?.id ?? filteredUploads.value[0]?.id ?? ''
  if (!filteredUploads.value.some((item) => item.id === form.dataset_id)) {
    form.dataset_id = filteredUploads.value.find((item) => item.metadata?.preferred_target_time)?.id ?? filteredUploads.value[0]?.id ?? ''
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
      task_type: '时序重建',
      params: {
        start_date: form.start_date,
        end_date: form.end_date,
        interval_days: Number(form.interval_days),
        device_preference: form.device_preference,
      },
    })
    task.value = created
    syncFormWithTask(created)
    feedbackTone.value = 'success'
    feedbackMessage.value = '时序重建任务已提交。'
    pollTask(created.id)
  } catch (error) {
    feedbackTone.value = 'danger'
    feedbackMessage.value = '时序重建任务提交失败，请检查起止时间和输入数据。'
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
        <h1>时序重建</h1>
        <p class="page-subtitle">根据起始时间、结束时间和时间间隔批量生成多幅重建影像，不再只围绕单个目标时刻。</p>
      </div>
    </section>

    <section class="split-layout model-layout">
      <section class="surface-card form-panel">
        <div class="panel-title">重建任务参数</div>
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
            <label>起始时间</label>
            <input v-model="form.start_date" type="date" />
          </div>
          <div class="form-field">
            <label>结束时间</label>
            <input v-model="form.end_date" type="date" />
          </div>
          <div class="form-field">
            <label>时间间隔（天）</label>
            <input v-model.number="form.interval_days" type="number" min="1" />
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
          <button class="button-primary" :disabled="submitDisabled" @click="submit">{{ submitting ? '启动中...' : '启动时序重建' }}</button>
          <RouterLink class="button-ghost" to="/upload">去数据接入</RouterLink>
        </div>
        <p v-if="feedbackMessage" class="inline-feedback" :class="feedbackTone">{{ feedbackMessage }}</p>
      </section>

      <section class="surface-card result-panel">
        <template v-if="!task">
          <div class="empty-state">
            <strong>等待时序重建任务启动</strong>
            <p>这里会展示生成日期列表、每个日期对应的重建图以及日志下载。</p>
          </div>
        </template>

        <template v-else-if="showRunning">
          <div class="run-card">
            <div>
              <div class="eyebrow">任务执行中</div>
              <h2>正在批量生成时序重建结果</h2>
              <p class="muted">任务 {{ task.id }}</p>
            </div>
            <div class="run-percent">{{ task.progress }}%</div>
          </div>
        </template>

        <template v-else-if="showFailed">
          <div class="empty-state">
            <strong>时序重建任务执行失败</strong>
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

          <div class="helper-card">
            <strong>输入时间范围</strong>
            <p>{{ task.result.input_time_range || '未提供时间范围' }}</p>
            <p class="muted">{{ task.result.date_note }}</p>
          </div>

          <div v-if="task.result.generated_dates?.length" class="sequence-card">
            <strong>生成日期列表</strong>
            <div class="sequence-tags">
              <span v-for="label in task.result.generated_dates" :key="label">{{ label }}</span>
            </div>
          </div>

          <div class="result-gallery">
            <figure v-for="item in task.result.image_gallery || []" :key="item.label">
              <figcaption>{{ item.label }}</figcaption>
              <img :src="item.image" :alt="item.label" />
            </figure>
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
