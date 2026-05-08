<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, reactive, ref, watch } from 'vue'
import { useRoute } from 'vue-router'
import ModuleValidationPanel from '../components/ModuleValidationPanel.vue'
import { createTask, fetchModels, fetchTask, fetchTasks, fetchUploads } from '../services/api'
import type { ModelVersion, TaskRecord, UploadRecord } from '../types/api'
import { buildModuleValidationSummary, createRuleValidationItem, createValidationItem } from '../utils/moduleValidation'

const route = useRoute()
const uploads = ref<UploadRecord[]>([])
const models = ref<ModelVersion[]>([])
const task = ref<TaskRecord | null>(null)
const submitting = ref(false)
const feedback = ref('')
const form = reactive({
  dataset_id: '',
  model_version_id: '',
  device_preference: 'auto',
  epochs: 1,
  batch_size: 4,
})
let timer: number | undefined

const cropUploadPriority = (item: UploadRecord) => {
  if (item.id === 'upload-zhaoyuan-crop-eval') return 0
  if (item.id === 'upload-zhaoyuan-image' || item.metadata?.source_kind === 'crop_eval_with_label') return 1
  if (item.id === 'upload-597-gee-image' || item.id === 'upload-online-naip-hr' || item.metadata?.source_kind === 'customer_gee_scene') return 2
  if (item.upload_type === 'raster_scene') return 3
  if (item.metadata?.source_kind === 'derived_from_anytime' || item.upload_type === 'derived_raster') return 4
  return 5
}

const uploadOptionLabel = (item: UploadRecord) => {
  if (item.id === 'upload-zhaoyuan-crop-eval' || item.metadata?.source_kind === 'crop_eval_with_label') {
    return `${item.filename} · 带标签测试`
  }
  if (item.id === 'upload-597-gee-image' || item.id === 'upload-online-naip-hr' || item.metadata?.source_kind === 'customer_gee_scene') {
    return `${item.filename} · 597真实GEE`
  }
  if (item.metadata?.source_kind === 'derived_from_anytime' || item.upload_type === 'derived_raster') {
    return `${item.filename} · 派生结果`
  }
  return item.filename
}

const availableUploads = computed(() => {
  const rasterUploads = uploads.value.filter(
    (item) =>
      ['raster_scene', 'derived_raster'].includes(item.upload_type) &&
      (item.metadata?.compatible_modules || []).includes('作物分类'),
  )
  const sorted = [...rasterUploads].sort((left, right) => {
    const priorityDiff = cropUploadPriority(left) - cropUploadPriority(right)
    if (priorityDiff !== 0) return priorityDiff
    return left.filename.localeCompare(right.filename, 'zh-CN')
  })
  const unique = new Map<string, UploadRecord>()
  for (const item of sorted) {
    const key = item.file_path || item.id
    if (!unique.has(key)) unique.set(key, item)
  }
  return Array.from(unique.values())
})
const preferredDatasetId = computed(
  () =>
    availableUploads.value.find((item) => item.id === 'upload-597-gee-image')?.id ||
    availableUploads.value.find((item) => item.id === 'upload-online-naip-hr')?.id ||
    availableUploads.value.find((item) => item.metadata?.source_kind === 'customer_gee_scene')?.id ||
    availableUploads.value.find((item) => item.filename.toLowerCase().includes('s2_597'))?.id ||
    availableUploads.value.find((item) => item.id === 'upload-zhaoyuan-crop-eval')?.id ||
    availableUploads.value.find((item) => item.metadata?.source_kind === 'crop_eval_with_label')?.id ||
    availableUploads.value[0]?.id ||
    '',
)
const cropModels = computed(() => models.value.filter((item) => item.family === 'CropClassification'))
const selectedUpload = computed(() => availableUploads.value.find((item) => item.id === form.dataset_id) ?? null)
const validationSummary = computed(() =>
  buildModuleValidationSummary({
    moduleName: '作物分类',
    upload: selectedUpload.value,
    extraItems: selectedUpload.value
      ? [
          createRuleValidationItem(
            '训练轮数',
            Number(form.epochs) > 0,
            `当前训练轮数为 ${Number(form.epochs)}，满足最小训练要求。`,
            '训练轮数必须大于 0。',
          ),
          createRuleValidationItem(
            '批大小',
            Number(form.batch_size) > 0,
            `当前批大小为 ${Number(form.batch_size)}，可以启动分类任务。`,
            '批大小必须大于 0。',
          ),
          createValidationItem(
            '标签配套',
            selectedUpload.value.metadata?.label_available
              ? '当前样本带有标签参考，结果页会输出 OA、mIoU 和混淆矩阵等验证指标。'
              : '当前样本不带标签，任务可以运行，但结果页只展示预测结果和面积统计。',
            selectedUpload.value.metadata?.label_available ? 'success' : 'warning',
          ),
        ]
      : [],
  }),
)
const submitDisabled = computed(
  () => submitting.value || !form.dataset_id || !form.model_version_id || !validationSummary.value.canSubmit,
)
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
const cropPreviewPriority = (label?: string) => {
  if (label === '原始影像预览') return 0
  if (label === '分类预测') return 1
  if (label === '标签真值') return 2
  if (label === '分类叠加图') return 3
  if (label === '彩色分类图') return 4
  return 5
}
const hasPreferredCropVisuals = (record?: TaskRecord | null) => {
  const result = record?.result
  if (!result) return false
  return Boolean(
    (String(result.main_image || '').includes('classification_overlay') ||
      String(result.main_image || '').includes('source_preview') ||
      String(result.preview_image || '').includes('classification_overlay') ||
      String(result.preview_image || '').includes('source_preview') ||
      result.image_gallery?.some(
        (item) =>
          (item.label === '分类叠加图' || item.label === '原始影像预览') &&
          isRenderableImage(item.image),
      )),
  )
}
const cropPreviewItems = computed(() => {
  const result = task.value?.result
  if (!result) return []
  const preferredLabels = result.image_gallery?.some((item) => item.label === '标签真值')
    ? ['原始影像预览', '分类预测', '标签真值']
    : ['原始影像预览', '分类预测', '彩色分类图', '分类叠加图']
  const gallery = (result.image_gallery || [])
    .filter((item) => preferredLabels.includes(item.label) && isRenderableImage(item.image))
    .sort((left, right) => cropPreviewPriority(left.label) - cropPreviewPriority(right.label))
    .map((item) => ({ ...item, image: withCacheBust(item.image) }))
  if (gallery.length) return gallery
  return [
    { label: '原始影像预览', image: withCacheBust(result.preview_image) },
    { label: '分类预测', image: withCacheBust(result.secondary_image || result.main_image) },
    { label: '标签真值', image: withCacheBust(result.reference_image) },
  ].filter((item) => isRenderableImage(item.image))
})

const stopPolling = () => {
  if (timer) window.clearInterval(timer)
}

const pollTask = (taskId: string) => {
  stopPolling()
  timer = window.setInterval(async () => {
    const nextTask = await fetchTask(taskId)
    task.value = nextTask
    if (nextTask.status === 'completed' || nextTask.status === 'failed') stopPolling()
  }, 2000)
}

const loadLatestTask = async () => {
  const tasks = await fetchTasks()
  const latest =
    tasks.find((item) => item.model_family === 'CropClassification' && item.status === 'completed' && hasPreferredCropVisuals(item)) ??
    tasks.find(
      (item) =>
        item.model_family === 'CropClassification' &&
        item.status === 'completed' &&
        (isRenderableImage(item.result?.main_image) ||
          isRenderableImage(item.result?.preview_image) ||
          isRenderableImage(item.result?.overlay_image) ||
          isRenderableImage(item.result?.secondary_image) ||
          Boolean(item.result?.image_gallery?.some((entry) => isRenderableImage(entry.image)))),
    ) ?? tasks.find((item) => item.model_family === 'CropClassification')
  if (latest) {
    task.value = latest
  }
}

const submit = async () => {
  submitting.value = true
  try {
    const created = await createTask({
      model_family: 'CropClassification',
      model_version_id: form.model_version_id,
      dataset_id: form.dataset_id,
      task_type: '作物分类',
      params: {
        device_preference: form.device_preference,
        epochs: Number(form.epochs),
        batch_size: Number(form.batch_size),
      },
    })
    task.value = created
    feedback.value = '作物分类任务已提交。'
    pollTask(created.id)
  } catch (error: any) {
    feedback.value = error?.response?.data?.detail ?? '作物分类任务提交失败。'
  } finally {
    submitting.value = false
  }
}

watch(
  () => route.query.taskId,
  async (value) => {
    if (typeof value === 'string' && value) task.value = await fetchTask(value)
  },
  { immediate: true },
)

onMounted(async () => {
  ;[uploads.value, models.value] = await Promise.all([fetchUploads(), fetchModels()])
  form.dataset_id ||= (typeof route.query.datasetId === 'string' ? route.query.datasetId : '') || preferredDatasetId.value
  if (!availableUploads.value.some((item) => item.id === form.dataset_id)) {
    form.dataset_id = preferredDatasetId.value
  }
  form.model_version_id ||= cropModels.value[0]?.id || ''
  if (!cropModels.value.some((item) => item.id === form.model_version_id)) {
    form.model_version_id = cropModels.value[0]?.id || ''
  }
  if (typeof route.query.taskId !== 'string') {
    await loadLatestTask()
  }
})

onBeforeUnmount(stopPolling)
</script>

<template>
  <div class="app-page model-page">
    <section class="page-header">
      <div>
        <div class="eyebrow">U-Net</div>
        <h1>作物分类</h1>
        <p class="page-subtitle">使用轻量 U-Net 执行像素级作物分类，类别映射为 0=其他、1=大豆、2=水稻、3=玉米。</p>
      </div>
    </section>
    <section class="split-layout model-layout">
      <section class="surface-card form-panel">
        <div class="panel-title">分类任务参数</div>
        <div class="form-grid">
          <div class="form-field">
            <label>输入影像</label>
            <select v-model="form.dataset_id">
              <option v-for="item in availableUploads" :key="item.id" :value="item.id">{{ uploadOptionLabel(item) }}</option>
            </select>
          </div>
          <div class="form-field">
            <label>模型版本</label>
            <select v-model="form.model_version_id">
              <option v-for="item in cropModels" :key="item.id" :value="item.id">{{ item.version }}</option>
            </select>
          </div>
          <div class="form-field">
            <label>训练轮数</label>
            <input v-model.number="form.epochs" type="number" min="1" />
          </div>
          <div class="form-field">
            <label>批大小</label>
            <input v-model.number="form.batch_size" type="number" min="1" />
          </div>
        </div>
        <ModuleValidationPanel :summary="validationSummary" />
        <div v-if="selectedUpload" class="helper-card dataset-note">
          <strong>当前样本说明</strong>
          <p>{{ selectedUpload.metadata?.dataset_summary || '当前样本未提供额外说明。' }}</p>
          <p class="muted">{{ selectedUpload.metadata?.runtime_hint || '未提供运行提示。' }}</p>
        </div>
        <div class="action-row form-actions">
          <button class="button-primary" :disabled="submitDisabled" @click="submit">
            {{ submitting ? '启动中...' : '启动作物分类' }}
          </button>
        </div>
        <p v-if="feedback" class="inline-feedback success">{{ feedback }}</p>
      </section>
      <section class="surface-card result-panel">
        <template v-if="!task">
          <div class="empty-state"><strong>等待作物分类任务启动</strong></div>
        </template>
        <template v-else-if="task.status === 'completed' && task.result">
          <h2>{{ task.result.headline }}</h2>
          <div class="metrics-grid">
            <article v-for="metric in task.result.metrics" :key="metric.label" class="metric-card compact">
              <small>{{ metric.label }}</small>
              <strong>{{ metric.value }}</strong>
            </article>
          </div>
          <section
            v-if="task.result.classification_metrics_table"
            class="deeplab-metrics-table-wrap"
          >
            <h3 class="deeplab-table-title">{{ task.result.classification_metrics_table.title }}</h3>
            <table class="doc-style-metrics-table">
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
          </section>
          <div v-if="cropPreviewItems.length" class="result-gallery crop-result-gallery">
            <figure v-for="item in cropPreviewItems" :key="`${item.label}-${item.image}`">
              <figcaption>{{ item.label }}</figcaption>
              <img :src="item.image" :alt="item.label" />
            </figure>
          </div>
          <table v-if="task.result.table_rows?.length" class="data-table">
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
          <p class="muted">{{ task.result.runtime_note }}</p>
          <div class="download-row">
            <a v-for="item in task.result.downloads" :key="item.url" class="button-ghost" :href="item.url" target="_blank" rel="noreferrer">{{ item.name }}</a>
          </div>
        </template>
        <template v-else-if="task.status === 'failed'">
          <div class="empty-state">
            <strong>作物分类任务失败</strong>
            <p>{{ task.error_message || task.logs[task.logs.length - 1] }}</p>
          </div>
        </template>
        <template v-else>
          <div class="run-card"><h2>正在训练并推理 U-Net</h2><div class="run-percent">{{ task.progress }}%</div></div>
        </template>
      </section>
    </section>
  </div>
</template>

<style scoped>
.deeplab-metrics-table-wrap {
  margin: 1rem 0 1.25rem;
  padding: 1rem 1.1rem;
  border-radius: 12px;
  border: 1px solid color-mix(in srgb, var(--border-subtle, #2a3344) 85%, transparent);
  background: color-mix(in srgb, var(--surface-elevated, #141a24) 92%, transparent);
}

.deeplab-table-title {
  margin: 0 0 0.75rem;
  font-size: 0.95rem;
  font-weight: 600;
  letter-spacing: 0.02em;
  color: var(--text-primary, #e8ecf4);
}

.doc-style-metrics-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.875rem;
  font-variant-numeric: tabular-nums;
}

.doc-style-metrics-table thead tr {
  border-top: 2px solid var(--text-dim, #8b94a8);
  border-bottom: 1px solid var(--text-dim, #8b94a8);
}

.doc-style-metrics-table tbody tr:last-child {
  border-bottom: 2px solid var(--text-dim, #8b94a8);
}

.doc-style-metrics-table th,
.doc-style-metrics-table td {
  padding: 0.45rem 0.65rem;
  text-align: center;
}

.doc-style-metrics-table th:first-child,
.doc-style-metrics-table td:first-child {
  text-align: left;
}

.doc-style-metrics-table tbody tr:not(.accuracy-row):hover {
  background: color-mix(in srgb, var(--accent-muted, #3d5a80) 12%, transparent);
}

.doc-style-metrics-table .accuracy-row td {
  padding-top: 0.55rem;
}
</style>
