<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, reactive, ref, watch } from 'vue'
import type { EChartsOption } from 'echarts'
import { useRoute } from 'vue-router'
import EChartPanel from './EChartPanel.vue'
import ModuleValidationPanel from './ModuleValidationPanel.vue'
import { createTask, fetchModels, fetchTask, fetchTasks, fetchUploads, queryIndexPixel } from '../services/api'
import type {
  IndexQueryResponse,
  ModelFamily,
  ModelVersion,
  TaskRecord,
  TaskResultChart,
  TimeSliceResult,
  UploadRecord,
} from '../types/api'
import { buildModuleValidationSummary, createValidationItem } from '../utils/moduleValidation'

interface WorkbenchConfig {
  modelFamily: Extract<ModelFamily, 'VegetationIndex' | 'SalinityIndex'>
  taskType: string
  title: string
  subtitle: string
  formulas: readonly string[]
  colorGuide: string
  valueSemantics: string
  submitLabel: string
  runningLabel: string
  idleLabel: string
  failedLabel: string
}

const props = defineProps<{
  config: WorkbenchConfig
}>()

const route = useRoute()
const uploads = ref<UploadRecord[]>([])
const models = ref<ModelVersion[]>([])
const task = ref<TaskRecord | null>(null)
const submitting = ref(false)
const feedback = ref('')
const hoverPending = ref(false)
const pinPending = ref(false)
const queryError = ref('')

const hoverPoint = ref<{ x: number; y: number } | null>(null)
const hoverQuery = ref<IndexQueryResponse | null>(null)
const pinnedQuery = ref<IndexQueryResponse | null>(null)
const activeTimeLabel = ref('')

const form = reactive({
  dataset_id: '',
  model_version_id: '',
})

let timer: number | undefined
let hoverTimer: number | undefined
let hoverRequestToken = 0
let uploadSyncToken = 0

const stopPolling = () => {
  if (timer) window.clearInterval(timer)
}

const clearHoverTimer = () => {
  if (hoverTimer) window.clearTimeout(hoverTimer)
}

const wait = (ms: number) => new Promise<void>((resolve) => window.setTimeout(resolve, ms))

const formatIndexValue = (value: number | null | undefined, digits = 4) =>
  typeof value === 'number' && Number.isFinite(value) ? value.toFixed(digits) : '--'

const withCacheBust = (image?: string | null) => {
  if (!image) return ''
  const stamp = encodeURIComponent(task.value?.updated_at || task.value?.completed_at || '')
  return stamp ? `${image}${image.includes('?') ? '&' : '?'}v=${stamp}` : image
}

const uploadPriority = (item: UploadRecord) => {
  if (item.id === 'upload-597-gee-image' || item.id === 'upload-online-naip-hr' || item.metadata?.source_kind === 'customer_gee_scene') {
    return 0
  }
  if (item.metadata?.source_kind === 'derived_from_anytime' || item.upload_type === 'derived_raster') {
    return 1
  }
  if (item.id === 'upload-zhaoyuan-crop-eval' || item.metadata?.source_kind === 'crop_eval_with_label') {
    return 2
  }
  return 3
}

const uploadOptionLabel = (item: UploadRecord) => {
  if (item.id === 'upload-597-gee-image' || item.id === 'upload-online-naip-hr' || item.metadata?.source_kind === 'customer_gee_scene') {
    return `${item.filename} · 597/517共享输入`
  }
  if (item.metadata?.source_kind === 'derived_from_anytime' || item.upload_type === 'derived_raster') {
    return `${item.filename} · 时序派生结果`
  }
  if (item.id === 'upload-zhaoyuan-crop-eval' || item.metadata?.source_kind === 'crop_eval_with_label') {
    return `${item.filename} · 肇源样本`
  }
  return item.filename
}

const dataOptions = computed(() => {
  const compatible = uploads.value.filter((item) => (item.metadata?.compatible_modules || []).includes(props.config.taskType))
  return [...compatible].sort((left, right) => {
    const priorityDiff = uploadPriority(left) - uploadPriority(right)
    if (priorityDiff !== 0) return priorityDiff
    return left.filename.localeCompare(right.filename, 'zh-CN')
  })
})

const preferredDatasetId = computed(
  () =>
    dataOptions.value.find((item) => item.id === 'upload-597-gee-image')?.id ||
    dataOptions.value.find((item) => item.id === 'upload-online-naip-hr')?.id ||
    dataOptions.value.find((item) => item.metadata?.source_kind === 'customer_gee_scene')?.id ||
    dataOptions.value.find((item) => item.filename.toLowerCase().includes('s2_597'))?.id ||
    dataOptions.value[0]?.id ||
    '',
)

const modelOptions = computed(() => models.value.filter((item) => item.family === props.config.modelFamily))
const selectedUpload = computed(() => dataOptions.value.find((item) => item.id === form.dataset_id) ?? null)
const validationSummary = computed(() =>
  buildModuleValidationSummary({
    moduleName: props.config.taskType,
    upload: selectedUpload.value,
    extraItems: selectedUpload.value
      ? [
          createValidationItem(
            '数据来源',
            selectedUpload.value.metadata?.source_kind === 'derived_from_anytime'
              ? '当前数据来自时序派生结果，适合直接进入指数分析。'
              : selectedUpload.value.metadata?.source_kind === 'customer_gee_scene'
              ? '当前数据来自 597 / 517 研究区共享输入，可直接用于指数计算。'
              : '当前数据已登记为指数分析可用输入。',
            'success',
          ),
        ]
      : [],
  }),
)
const submitDisabled = computed(
  () => submitting.value || !form.dataset_id || !form.model_version_id || !validationSummary.value.canSubmit,
)
const timeSlices = computed<TimeSliceResult[]>(() => task.value?.result?.time_slices ?? [])
const activeTimeSlice = computed(() => timeSlices.value.find((item) => item.label === activeTimeLabel.value) ?? null)
const activeIndexItems = computed(() =>
  (activeTimeSlice.value?.index_items ?? []).map((item) => ({
    ...item,
    image: withCacheBust(item.image),
  })),
)
const activeSliceDownloads = computed(() => activeTimeSlice.value?.index_items.map((item) => item.matrix_download) ?? [])
const legacyGallery = computed(() => task.value?.result?.image_gallery ?? [])
const legacyTableRows = computed(() => task.value?.result?.table_rows ?? [])
const supportsInteractive = computed(() => timeSlices.value.length > 0)
const compatibilityWarning = computed(() => task.value?.result?.compatibility_warning ?? '')
const isStaleIndexTask = (item: TaskRecord) => Boolean(item.result?.compatibility_warning)

const chartOption = computed<EChartsOption>(() => {
  const chart = task.value?.result?.chart
  if (!chart) {
    return {
      series: [],
    }
  }
  return buildChartOption(chart)
})

const buildChartOption = (chart: TaskResultChart): EChartsOption => ({
  tooltip: { trigger: 'axis' },
  legend: {
    top: 0,
    textStyle: { color: '#d5e8ff' },
    data: chart.series.map((item) => item.name),
  },
  grid: { left: 42, right: 18, top: 52, bottom: 28 },
  xAxis: {
    type: 'category',
    data: chart.x_labels,
    axisLabel: { color: '#a9c1db' },
    axisLine: { lineStyle: { color: 'rgba(123, 176, 255, 0.18)' } },
  },
  yAxis: {
    type: 'value',
    axisLabel: { color: '#a9c1db' },
    splitLine: { lineStyle: { color: 'rgba(123, 176, 255, 0.1)' } },
  },
  series: chart.series.map((item) => ({
    type: 'line',
    smooth: true,
    name: item.name,
    data: item.values,
    showSymbol: true,
    symbolSize: 7,
    lineStyle: { color: item.color || '#52d481', width: 3 },
    itemStyle: { color: item.color || '#52d481' },
    areaStyle: { color: `${item.color || '#52d481'}22` },
  })),
})

const selectedPointLabel = computed(() => {
  if (!pinnedQuery.value) return ''
  return `列 ${pinnedQuery.value.x} · 行 ${pinnedQuery.value.y}`
})

const hoverStatus = computed(() => {
  if (!hoverPoint.value) return '把鼠标移到单时点图像上即可查看坐标。'
  if (hoverPending.value) return `正在读取列 ${hoverPoint.value.x} / 行 ${hoverPoint.value.y} 的指数值...`
  if (hoverQuery.value && hoverQuery.value.time_label === activeTimeLabel.value) {
    const hasValidValue = Object.values(hoverQuery.value.values).some((value) => typeof value === 'number' && Number.isFinite(value))
    if (!hasValidValue) {
      return `列 ${hoverQuery.value.x} / 行 ${hoverQuery.value.y} · 当前像元位于无效区域。`
    }
    const values = Object.entries(hoverQuery.value.values)
      .map(([name, value]) => `${name}=${formatIndexValue(value, 4)}`)
      .join(' · ')
    return `列 ${hoverQuery.value.x} / 行 ${hoverQuery.value.y} · ${values}`
  }
  return `列 ${hoverPoint.value.x} / 行 ${hoverPoint.value.y}，点击可固定查询并展开局部矩阵。`
})

const markerPoint = computed(() => pinnedQuery.value ?? hoverQuery.value ?? null)
const markerStyle = computed(() => {
  const slice = activeTimeSlice.value
  const point = markerPoint.value
  if (!slice || !point) return {}
  const [heightRaw, widthRaw] = slice.matrix_shape
  const width = Number(widthRaw) || 1
  const height = Number(heightRaw) || 1
  return {
    left: `${(point.x / Math.max(width - 1, 1)) * 100}%`,
    top: `${(point.y / Math.max(height - 1, 1)) * 100}%`,
  }
})

const pinnedWindowTables = computed(() => {
  const window = pinnedQuery.value?.window
  if (!window) return []
  return Object.entries(window.indices).map(([name, values]) => ({
    name,
    values,
  }))
})

const pollTask = (taskId: string) => {
  stopPolling()
  timer = window.setInterval(async () => {
    const nextTask = await fetchTask(taskId)
    task.value = nextTask
    if (nextTask.status === 'completed' || nextTask.status === 'failed') stopPolling()
  }, 2000)
}

const resetQueryState = () => {
  clearHoverTimer()
  hoverPoint.value = null
  hoverQuery.value = null
  pinnedQuery.value = null
  hoverPending.value = false
  pinPending.value = false
  queryError.value = ''
}

const loadLatestTask = async () => {
  const tasks = await fetchTasks()
  const latest =
    tasks.find(
      (item) =>
        item.model_family === props.config.modelFamily &&
        item.status === 'completed' &&
        item.result?.time_slices?.length &&
        !isStaleIndexTask(item),
    ) ||
    tasks.find(
      (item) => item.model_family === props.config.modelFamily && item.status === 'completed' && !isStaleIndexTask(item),
    ) ||
    tasks.find((item) => item.model_family === props.config.modelFamily && item.status === 'completed' && item.result?.time_slices?.length) ||
    tasks.find((item) => item.model_family === props.config.modelFamily && item.status === 'completed') ||
    tasks.find((item) => item.model_family === props.config.modelFamily) ||
    null
  if (latest) {
    task.value = await fetchTask(latest.id)
  }
}

const syncSelectedDataset = (requestedDatasetId = '') => {
  if (requestedDatasetId && dataOptions.value.some((item) => item.id === requestedDatasetId)) {
    form.dataset_id = requestedDatasetId
    return
  }
  if (form.dataset_id && dataOptions.value.some((item) => item.id === form.dataset_id)) {
    return
  }
  form.dataset_id = preferredDatasetId.value
}

const syncSelectedModel = () => {
  if (!modelOptions.value.some((item) => item.id === form.model_version_id)) {
    form.model_version_id = modelOptions.value[0]?.id || ''
  }
}

const refreshUploadsFromRoute = async (requestedDatasetId = '', sourceTaskId = '') => {
  const syncToken = ++uploadSyncToken
  uploads.value = await fetchUploads()
  if (syncToken !== uploadSyncToken) return

  if (requestedDatasetId && !uploads.value.some((item) => item.id === requestedDatasetId) && sourceTaskId) {
    for (let attempt = 0; attempt < 4; attempt += 1) {
      const sourceTask = await fetchTask(sourceTaskId).catch(() => null)
      if (syncToken !== uploadSyncToken) return
      if (!sourceTask || sourceTask.status !== 'completed' || sourceTask.result?.source_dataset_id !== requestedDatasetId) {
        break
      }
      await wait(400)
      uploads.value = await fetchUploads()
      if (syncToken !== uploadSyncToken) return
      if (uploads.value.some((item) => item.id === requestedDatasetId)) {
        break
      }
    }
  }

  syncSelectedDataset(requestedDatasetId)
}

const submit = async () => {
  submitting.value = true
  try {
    const created = await createTask({
      model_family: props.config.modelFamily,
      model_version_id: form.model_version_id,
      dataset_id: form.dataset_id,
      task_type: props.config.taskType,
      params: {},
    })
    task.value = created
    feedback.value = `${props.config.taskType}任务已提交。`
    resetQueryState()
    pollTask(created.id)
  } catch (error: any) {
    feedback.value = error?.response?.data?.detail ?? `${props.config.taskType}任务提交失败。`
  } finally {
    submitting.value = false
  }
}

const pointerToMatrix = (event: MouseEvent) => {
  const slice = activeTimeSlice.value
  if (!slice) return null
  const surface = event.currentTarget as HTMLElement | null
  if (!surface) return null
  const rect = surface.getBoundingClientRect()
  if (rect.width <= 0 || rect.height <= 0) return null
  const [heightRaw, widthRaw] = slice.matrix_shape
  const width = Number(widthRaw)
  const height = Number(heightRaw)
  if (!width || !height) return null

  const relativeX = Math.min(Math.max((event.clientX - rect.left) / rect.width, 0), 0.999999)
  const relativeY = Math.min(Math.max((event.clientY - rect.top) / rect.height, 0), 0.999999)
  return {
    x: Math.min(width - 1, Math.max(0, Math.round(relativeX * (width - 1)))),
    y: Math.min(height - 1, Math.max(0, Math.round(relativeY * (height - 1)))),
  }
}

const requestHoverQuery = async (point: { x: number; y: number }) => {
  if (!task.value || !activeTimeSlice.value) return
  hoverPending.value = true
  queryError.value = ''
  const currentToken = ++hoverRequestToken
  try {
    const response = await queryIndexPixel(task.value.id, {
      time_label: activeTimeSlice.value.label,
      x: point.x,
      y: point.y,
      window_radius: 0,
    })
    if (currentToken === hoverRequestToken) {
      hoverQuery.value = response
    }
  } catch (error: any) {
    if (currentToken === hoverRequestToken) {
      queryError.value = error?.response?.data?.detail ?? '悬停查询失败。'
    }
  } finally {
    if (currentToken === hoverRequestToken) {
      hoverPending.value = false
    }
  }
}

const handleSurfaceMove = (event: MouseEvent) => {
  const point = pointerToMatrix(event)
  if (!point) return
  if (hoverPoint.value?.x === point.x && hoverPoint.value?.y === point.y) return
  hoverPoint.value = point
  clearHoverTimer()
  hoverTimer = window.setTimeout(() => {
    void requestHoverQuery(point)
  }, 140)
}

const handleSurfaceLeave = () => {
  clearHoverTimer()
  hoverPoint.value = null
  hoverPending.value = false
  if (!pinnedQuery.value) {
    hoverQuery.value = null
  }
}

const handleSurfaceClick = async (event: MouseEvent) => {
  const point = pointerToMatrix(event)
  if (!point || !task.value || !activeTimeSlice.value) return
  pinPending.value = true
  queryError.value = ''
  try {
    pinnedQuery.value = await queryIndexPixel(task.value.id, {
      time_label: activeTimeSlice.value.label,
      x: point.x,
      y: point.y,
      window_radius: 2,
    })
  } catch (error: any) {
    queryError.value = error?.response?.data?.detail ?? '固定查询失败。'
  } finally {
    pinPending.value = false
  }
}

watch(
  () => route.query.taskId,
  async (value) => {
    if (typeof value === 'string' && value) {
      task.value = await fetchTask(value)
      resetQueryState()
      return
    }
    await loadLatestTask()
    resetQueryState()
  },
)

watch(
  () =>
    `${typeof route.query.datasetId === 'string' ? route.query.datasetId : ''}|${
      typeof route.query.sourceTaskId === 'string' ? route.query.sourceTaskId : ''
    }`,
  async () => {
    await refreshUploadsFromRoute(
      typeof route.query.datasetId === 'string' ? route.query.datasetId : '',
      typeof route.query.sourceTaskId === 'string' ? route.query.sourceTaskId : '',
    )
  },
)

watch(
  timeSlices,
  (slices) => {
    if (!slices.length) {
      activeTimeLabel.value = ''
      return
    }
    if (!slices.some((item) => item.label === activeTimeLabel.value)) {
      activeTimeLabel.value = slices[0].label
    }
  },
  { immediate: true },
)

watch(
  () => `${task.value?.id || ''}|${activeTimeLabel.value}`,
  () => resetQueryState(),
)

onMounted(async () => {
  models.value = await fetchModels()
  syncSelectedModel()
  await refreshUploadsFromRoute(
    typeof route.query.datasetId === 'string' ? route.query.datasetId : '',
    typeof route.query.sourceTaskId === 'string' ? route.query.sourceTaskId : '',
  )
  if (typeof route.query.taskId === 'string' && route.query.taskId) {
    task.value = await fetchTask(route.query.taskId)
  } else {
    await loadLatestTask()
  }
})

onBeforeUnmount(() => {
  stopPolling()
  clearHoverTimer()
})
</script>

<template>
  <div class="app-page model-page">
    <section class="page-header">
      <div>
        <div class="eyebrow">Index</div>
        <h1>{{ config.title }}</h1>
        <p class="page-subtitle">{{ config.subtitle }}</p>
      </div>
    </section>

    <section class="split-layout model-layout">
      <section class="surface-card form-panel">
        <div class="panel-title">指数任务参数</div>

        <div class="form-grid">
          <div class="form-field">
            <label>输入数据</label>
            <select v-model="form.dataset_id">
              <option v-for="item in dataOptions" :key="item.id" :value="item.id">{{ uploadOptionLabel(item) }}</option>
            </select>
          </div>
          <div class="form-field">
            <label>模型版本</label>
            <select v-model="form.model_version_id">
              <option v-for="item in modelOptions" :key="item.id" :value="item.id">{{ item.version }}</option>
            </select>
          </div>
        </div>
        <ModuleValidationPanel :summary="validationSummary" />

        <div v-if="selectedUpload" class="helper-card dataset-card">
          <strong>当前数据源</strong>
          <p>{{ selectedUpload.metadata?.dataset_summary || selectedUpload.filename }}</p>
          <p class="muted">{{ selectedUpload.metadata?.runtime_hint }}</p>
        </div>

        <div class="helper-card">
          <strong>当前公式</strong>
          <p v-for="formula in config.formulas" :key="formula">{{ formula }}</p>
          <p class="muted">{{ config.colorGuide }}</p>
          <p class="muted">{{ config.valueSemantics }}</p>
        </div>

        <div class="action-row form-actions">
          <button class="button-primary" :disabled="submitDisabled" @click="submit">
            {{ submitting ? '启动中...' : config.submitLabel }}
          </button>
        </div>
        <p v-if="feedback" class="inline-feedback success">{{ feedback }}</p>
      </section>

      <section class="surface-card result-panel">
        <template v-if="!task">
          <div class="empty-state">
            <strong>{{ config.idleLabel }}</strong>
          </div>
        </template>

        <template v-else-if="task.status === 'completed' && task.result">
          <h2>{{ task.result.headline }}</h2>

          <div v-if="compatibilityWarning" class="compatibility-warning">
            <strong>历史结果已过期</strong>
            <p>{{ compatibilityWarning }}</p>
          </div>

          <div class="metrics-grid">
            <article v-for="metric in task.result.metrics" :key="metric.label" class="metric-card compact">
              <small>{{ metric.label }}</small>
              <strong>{{ metric.value }}</strong>
            </article>
          </div>

          <EChartPanel
            v-if="task.result.chart"
            :title="task.result.chart.title"
            :subtitle="task.result.chart.subtitle"
            :option="chartOption"
          />

          <section v-if="supportsInteractive && activeTimeSlice" class="interactive-section">
            <div class="interactive-toolbar">
              <div class="form-field time-field">
                <label>单时间点</label>
                <select v-model="activeTimeLabel">
                  <option v-for="slice in timeSlices" :key="slice.label" :value="slice.label">{{ slice.label }}</option>
                </select>
              </div>
              <div class="summary-chip">
                尺寸 {{ activeTimeSlice.matrix_shape[1] }} × {{ activeTimeSlice.matrix_shape[0] }}
              </div>
            </div>

            <div class="download-row slice-downloads">
              <a
                v-for="item in activeSliceDownloads"
                :key="item.url"
                class="button-ghost"
                :href="item.url"
                target="_blank"
                rel="noreferrer"
              >
                下载 {{ item.name }}
              </a>
            </div>

            <p class="muted interaction-note">悬停查看坐标与即时数值，点击可固定像元并展开局部矩阵。</p>

            <div class="slice-metrics">
              <article v-for="item in activeIndexItems" :key="item.name" class="slice-metric">
                <strong>{{ item.name }}</strong>
                <span>min {{ item.min }}</span>
                <span>max {{ item.max }}</span>
                <span>mean {{ item.mean }}</span>
                <span>std {{ item.std }}</span>
              </article>
            </div>

            <div class="interactive-gallery">
              <figure v-for="item in activeIndexItems" :key="item.name" class="query-figure">
                <figcaption>{{ item.name }} · {{ activeTimeSlice.label }}</figcaption>
                <div class="query-surface" @mousemove="handleSurfaceMove" @mouseleave="handleSurfaceLeave" @click="handleSurfaceClick">
                  <img :src="item.image" :alt="`${item.name} ${activeTimeSlice.label}`" />
                  <div v-if="markerPoint" class="query-marker" :style="markerStyle" />
                </div>
              </figure>
            </div>

            <div class="query-readout">
              <div>
                <strong>悬停读取</strong>
                <p>{{ hoverStatus }}</p>
              </div>
              <button v-if="pinnedQuery" class="button-secondary" :disabled="pinPending" @click="pinnedQuery = null">清除固定点</button>
            </div>

            <div v-if="queryError" class="query-error">{{ queryError }}</div>

            <div v-if="pinnedQuery" class="pinned-panel">
              <div class="pinned-summary">
                <strong>固定查询像元</strong>
                <p>{{ activeTimeSlice.label }} · {{ selectedPointLabel }}</p>
                <div class="pinned-values">
                  <span v-for="(value, name) in pinnedQuery.values" :key="name">{{ name }} = {{ formatIndexValue(value, 4) }}</span>
                </div>
              </div>

              <div class="window-grid">
                <article v-for="table in pinnedWindowTables" :key="table.name" class="window-card">
                  <h3>{{ table.name }} 局部矩阵</h3>
                  <div class="matrix-shell">
                    <table class="matrix-table">
                      <thead>
                        <tr>
                          <th>y\\x</th>
                          <th v-for="column in pinnedQuery.window?.columns || []" :key="column">{{ column }}</th>
                        </tr>
                      </thead>
                      <tbody>
                        <tr v-for="(row, rowIndex) in table.values" :key="rowIndex">
                          <th>{{ pinnedQuery.window?.rows[rowIndex] }}</th>
                          <td v-for="(value, columnIndex) in row" :key="`${rowIndex}-${columnIndex}`">{{ formatIndexValue(value, 4) }}</td>
                        </tr>
                      </tbody>
                    </table>
                  </div>
                </article>
              </div>
            </div>
          </section>

          <section v-else class="legacy-block">
            <p class="muted">该历史结果未包含单时点查询结构，重新运行任务后可启用像元悬停 / 点击查询。</p>
            <div class="result-gallery">
              <figure v-for="item in legacyGallery" :key="item.label">
                <figcaption>{{ item.label }}</figcaption>
                <img :src="withCacheBust(item.image)" :alt="item.label" />
              </figure>
            </div>
          </section>

          <table v-if="legacyTableRows.length" class="data-table">
            <thead>
              <tr>
                <th v-for="(_value, key) in legacyTableRows[0]" :key="key">{{ key }}</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="(row, index) in legacyTableRows" :key="index">
                <td v-for="(value, key) in row" :key="key">{{ value }}</td>
              </tr>
            </tbody>
          </table>

          <p class="muted">{{ task.result.runtime_note }}</p>
          <p v-for="item in task.result.limitations || []" :key="item" class="muted">{{ item }}</p>

          <div class="download-row">
            <a
              v-for="item in task.result.downloads.filter((download) => download.url)"
              :key="item.url"
              class="button-ghost"
              :href="item.url"
              target="_blank"
              rel="noreferrer"
            >
              {{ item.name }}
            </a>
          </div>
        </template>

        <template v-else-if="task.status === 'failed'">
          <div class="empty-state">
            <strong>{{ config.failedLabel }}</strong>
            <p>{{ task.error_message || task.logs[task.logs.length - 1] }}</p>
          </div>
        </template>

        <template v-else>
          <div class="run-card">
            <h2>{{ config.runningLabel }}</h2>
            <div class="run-percent">{{ task.progress }}%</div>
          </div>
        </template>
      </section>
    </section>
  </div>
</template>

<style scoped>
.interactive-section {
  display: grid;
  gap: 16px;
}

.interactive-toolbar {
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  align-items: end;
  justify-content: space-between;
}

.time-field {
  min-width: 240px;
}

.summary-chip {
  display: inline-flex;
  align-items: center;
  min-height: 40px;
  padding: 0 14px;
  border-radius: 12px;
  background: rgba(13, 41, 69, 0.68);
  border: 1px solid rgba(111, 183, 255, 0.18);
  color: #dceeff;
}

.slice-downloads {
  margin-top: -4px;
}

.interaction-note {
  margin: 0;
}

.slice-metrics {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  gap: 12px;
}

.slice-metric {
  display: grid;
  gap: 6px;
  padding: 14px 16px;
  border-radius: 14px;
  border: 1px solid rgba(107, 167, 255, 0.16);
  background: rgba(10, 28, 46, 0.72);
  color: #dceeff;
}

.interactive-gallery {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
  gap: 16px;
}

.query-figure {
  display: grid;
  gap: 10px;
}

.query-figure figcaption {
  color: #dceeff;
  font-weight: 600;
}

.query-surface {
  position: relative;
  overflow: hidden;
  border-radius: 18px;
  border: 1px solid rgba(111, 183, 255, 0.18);
  cursor: crosshair;
  background: rgba(5, 18, 30, 0.84);
}

.query-surface img {
  display: block;
  width: 100%;
  height: auto;
}

.query-marker {
  position: absolute;
  width: 16px;
  height: 16px;
  margin-left: -8px;
  margin-top: -8px;
  border-radius: 999px;
  border: 2px solid #f8fbff;
  box-shadow: 0 0 0 4px rgba(43, 195, 124, 0.18);
  background: rgba(43, 195, 124, 0.4);
  pointer-events: none;
}

.query-readout {
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  align-items: center;
  justify-content: space-between;
  padding: 14px 16px;
  border-radius: 16px;
  border: 1px solid rgba(111, 183, 255, 0.14);
  background: rgba(8, 23, 37, 0.6);
}

.query-readout p,
.pinned-summary p {
  margin: 6px 0 0;
}

.query-error {
  padding: 12px 14px;
  border-radius: 14px;
  color: #ffb3b3;
  background: rgba(97, 14, 20, 0.55);
  border: 1px solid rgba(255, 117, 117, 0.2);
}

.compatibility-warning {
  margin: 14px 0 18px;
  padding: 14px 16px;
  border-radius: 16px;
  border: 1px solid rgba(255, 191, 92, 0.28);
  background: rgba(92, 56, 8, 0.34);
  color: #ffe3a4;
}

.compatibility-warning p {
  margin: 6px 0 0;
}

.pinned-panel {
  display: grid;
  gap: 14px;
}

.pinned-summary {
  padding: 16px 18px;
  border-radius: 16px;
  border: 1px solid rgba(111, 183, 255, 0.16);
  background: rgba(10, 28, 46, 0.76);
}

.pinned-values {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  margin-top: 10px;
  color: #dceeff;
}

.window-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
  gap: 14px;
}

.window-card {
  padding: 16px;
  border-radius: 16px;
  border: 1px solid rgba(111, 183, 255, 0.16);
  background: rgba(8, 23, 37, 0.72);
}

.window-card h3 {
  margin: 0 0 12px;
  font-size: 15px;
}

.matrix-shell {
  overflow: auto;
}

.matrix-table {
  width: max-content;
  min-width: 100%;
  border-collapse: collapse;
}

.matrix-table th,
.matrix-table td {
  padding: 8px 10px;
  border-bottom: 1px solid rgba(111, 183, 255, 0.12);
  text-align: right;
  white-space: nowrap;
}

.matrix-table th:first-child {
  text-align: left;
}

.legacy-block {
  display: grid;
  gap: 12px;
}

.dataset-card {
  margin-bottom: 12px;
}

@media (max-width: 900px) {
  .interactive-gallery,
  .window-grid {
    grid-template-columns: 1fr;
  }
}
</style>
