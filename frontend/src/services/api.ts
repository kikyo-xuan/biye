import axios from 'axios'
import type {
  AnalyticsPayload,
  DashboardSummary,
  HealthStatus,
  IndexQueryResponse,
  LoginPayload,
  LoginResponse,
  MapLayerRecord,
  ModelVersion,
  RegisterPayload,
  SystemOverview,
  TaskRecord,
  UploadRecord,
  UserCenterSummary,
  UserProfile,
} from '../types/api'

const api = axios.create({
  baseURL: '/api',
})

const fallbackTaskType = (modelFamily: TaskRecord['model_family'] | MapLayerRecord['model_family']) => {
  if (modelFamily === 'AnytimeFormer') return '时序重建'
  if (modelFamily === 'CropClassification') return '作物分类'
  if (modelFamily === 'VegetationIndex') return '植被覆盖指数'
  return '盐碱地指数'
}

const isIsoDate = (value?: string | null) => Boolean(value && /^\d{4}-\d{2}-\d{2}$/.test(value))
const frameLabel = (index: number) => `时序索引第 ${index + 1} 帧`

const hasRangeOverflow = (range: number[] | undefined, low: number, high: number) =>
  Array.isArray(range) &&
  range.length >= 2 &&
  typeof range[0] === 'number' &&
  typeof range[1] === 'number' &&
  (range[0] < low || range[1] > high)

const normalizeIndexResult = (task: TaskRecord) => {
  if (!task.result || !['VegetationIndex', 'SalinityIndex'].includes(task.model_family)) return task.result

  const result = { ...task.result }
  const valueRange = result.value_range ?? {}
  const overflow =
    (task.model_family === 'VegetationIndex' &&
      (hasRangeOverflow(valueRange.NDVI, -1, 1) || hasRangeOverflow(valueRange.EVI, -0.5, 2.5))) ||
    (task.model_family === 'SalinityIndex' &&
      (hasRangeOverflow(valueRange.NDSI, -1, 1) || hasRangeOverflow(valueRange.CRSI, -1, 1)))

  if (overflow) {
    result.compatibility_warning =
      '当前页面展示的是修复前生成的历史指数结果，表格和下载矩阵仍保留旧值。请重新提交一次任务，新的 NDVI/EVI 结果才会按修复后的量纲计算。'
  }

  return result
}

const normalizeAnytimeResult = (task: TaskRecord) => {
  if (task.model_family !== 'AnytimeFormer' || !task.result) return task.result

  const result = { ...task.result }
  const inputDates = result.input_dates ?? result.input_sequence ?? result.timeline ?? []
  const hasMetadataDates = inputDates.length > 0 && inputDates.every((item) => isIsoDate(item))

  if (!result.input_dates?.length && inputDates.length > 0) {
    result.input_dates = inputDates
  }
  if (!result.input_time_range && inputDates.length > 0) {
    result.input_time_range = hasMetadataDates
      ? `${inputDates[0]} ~ ${inputDates[inputDates.length - 1]}`
      : `${frameLabel(0)} ~ ${frameLabel(inputDates.length - 1)}`
  }
  if (!result.date_source) {
    result.date_source = inputDates.length ? (hasMetadataDates ? 'metadata' : 'internal_index') : 'unavailable'
  }

  if (task.task_type === '影像补全') {
    const focusIndex = inputDates.length ? Math.floor(inputDates.length / 2) : 0
    if (!result.display_date && hasMetadataDates && inputDates[focusIndex]) {
      result.display_date = inputDates[focusIndex]
    }
    if (!result.display_time_index && inputDates.length) {
      result.display_time_index = frameLabel(focusIndex)
    }
    if (!result.output_time_label) {
      result.output_time_label = result.display_date
        ? `当前展示的是补全后的 ${result.display_date} 影像。`
        : result.display_time_index
        ? `当前展示的是补全后的 ${result.display_time_index}。`
        : '当前展示的是补全结果中的代表时相。'
    }
  }

  if (task.task_type === '时序重建' && result.generated_dates?.length) {
    result.output_time_label ||= `当前任务从 ${task.params.start_date} 到 ${task.params.end_date} 每 ${task.params.interval_days} 天生成一幅重建影像。`
    result.date_note ||= '页面中的图像列表按生成日期展示，不再混用单个目标时刻。'
  }

  return result
}

const normalizeTaskRecord = (task: TaskRecord): TaskRecord => {
  const nextTask = {
    ...task,
    params: { ...task.params },
    started_at: task.started_at ?? null,
    completed_at: task.completed_at ?? null,
    duration_seconds: task.duration_seconds ?? null,
    error_message: task.error_message ?? null,
  }
  if (!nextTask.task_type || nextTask.task_type === '??????') {
    nextTask.task_type = fallbackTaskType(nextTask.model_family)
  }
  if (!nextTask.error_message && nextTask.status === 'failed' && nextTask.logs.length > 0) {
    nextTask.error_message = nextTask.logs[nextTask.logs.length - 1]
  }
  if (nextTask.result) {
    nextTask.result = normalizeAnytimeResult(nextTask)
    nextTask.result = normalizeIndexResult(nextTask)
  }
  return nextTask
}

api.interceptors.request.use((config) => {
  const token = localStorage.getItem('agritwin-token')
  if (token) {
    config.headers.Authorization = `Bearer ${token}`
  }
  return config
})

api.interceptors.response.use(
  (response) => response,
  (error) => {
    const status = error?.response?.status
    const requestUrl = String(error?.config?.url ?? '')
    if (status === 401 && !requestUrl.includes('/auth/login') && !requestUrl.includes('/auth/register')) {
      localStorage.removeItem('agritwin-token')
      localStorage.removeItem('agritwin-user')
      if (window.location.pathname !== '/login') {
        window.location.href = '/login'
      }
    }
    return Promise.reject(error)
  },
)

export const login = async (payload: LoginPayload) => (await api.post<LoginResponse>('/auth/login', payload)).data
export const register = async (payload: RegisterPayload) => (await api.post<LoginResponse>('/auth/register', payload)).data
export const fetchCurrentUser = async () => (await api.get<UserProfile>('/auth/me')).data
export const logout = async () => {
  await api.post('/auth/logout')
}
export const fetchDashboard = async () => normalizeDashboard((await api.get<DashboardSummary>('/dashboard/summary')).data)
export const fetchModels = async () => (await api.get<ModelVersion[]>('/models')).data
export const fetchHealth = async () => (await api.get<HealthStatus>('/health')).data
export const fetchSystemOverview = async () => (await api.get<SystemOverview>('/system/overview')).data
export const fetchUploads = async () => (await api.get<UploadRecord[]>('/uploads')).data
export const fetchData = async () => (await api.get<UploadRecord[]>('/data')).data
export const deleteData = async (dataId: string) => (await api.delete(`/data/${dataId}`)).data

export const uploadFiles = async (files: File[], uploadType: string) => {
  const formData = new FormData()
  formData.append('upload_type', uploadType)
  files.forEach((file) => formData.append('files', file))
  return (await api.post<UploadRecord[]>('/uploads', formData)).data
}

export const fetchTasks = async () => (await api.get<TaskRecord[]>('/tasks')).data.map(normalizeTaskRecord)
export const fetchTask = async (taskId: string) => normalizeTaskRecord((await api.get<TaskRecord>(`/tasks/${taskId}`)).data)
export const createTask = async (payload: Record<string, unknown>) => normalizeTaskRecord((await api.post<TaskRecord>('/tasks', payload)).data)
export const deleteTask = async (taskId: string) => (await api.delete(`/tasks/${taskId}`)).data
export const retryTask = async (taskId: string) => normalizeTaskRecord((await api.post<TaskRecord>(`/tasks/${taskId}/retry`)).data)
export const fetchTaskResult = async (taskId: string) => (await api.get(`/tasks/${taskId}/result`)).data
export const queryIndexPixel = async (
  taskId: string,
  params: { time_label: string; x: number; y: number; window_radius?: number },
) =>
  (
    await api.get<IndexQueryResponse>(`/tasks/${taskId}/index-query`, {
      params,
    })
  ).data
export const fetchTaskLogs = async (taskId: string) => (await api.get<string[]>(`/tasks/${taskId}/logs`)).data
export const fetchAnalytics = async () => (await api.get<AnalyticsPayload>('/analytics')).data
export const fetchMapLayers = async () => (await api.get<MapLayerRecord[]>('/map-layers')).data
export const fetchUserCenterSummary = async () => (await api.get<UserCenterSummary>('/user-center/summary')).data

const normalizeDashboard = (summary: DashboardSummary): DashboardSummary => ({
  ...summary,
  recent_tasks: summary.recent_tasks.map(normalizeTaskRecord),
})

export default api
