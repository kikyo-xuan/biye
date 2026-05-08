export interface LoginPayload {
  username: string
  password: string
}

export interface RegisterPayload {
  username: string
  password: string
  display_name: string
}

export interface UserProfile {
  username: string
  display_name: string
  role: 'admin' | 'user'
}

export interface LoginResponse {
  token: string
  user: UserProfile
}

export type ModelFamily = 'AnytimeFormer' | 'CropClassification' | 'VegetationIndex' | 'SalinityIndex'

export interface ModelVersion {
  id: string
  family: ModelFamily
  version: string
  summary: string
  default: boolean
  tasks: string[]
  input_hint: string
  environment: string
}

export interface UploadValidation {
  projection: string
  time_window: string
  roi: string
  bands: string
}

export interface UploadMetadata {
  source_kind?: string
  dataset_summary?: string
  runtime_hint?: string
  target_reference_available?: boolean
  preferred_target_time?: string | null
  supports_completion?: boolean
  supports_reconstruction?: boolean
  label_available?: boolean
  compatible_modules?: string[]
  source_task_id?: string
}

export interface UploadRecord {
  id: string
  filename: string
  upload_type: string
  size_kb: number
  created_at: string
  status: 'ready' | 'warning'
  owner_username?: string | null
  visibility?: 'private' | 'shared'
  validation: UploadValidation
  metadata?: UploadMetadata
  file_path?: string
}

export interface TaskResultChart {
  kind: 'line' | 'bar'
  title: string
  subtitle?: string
  x_labels: string[]
  series: Array<{ name: string; values: number[]; color?: string }>
}

/** Doc-style crop metrics table (表 3-3 layout: 类别 / P / R / F1 + 准确率). */
export interface ClassificationMetricsTable {
  title: string
  columns: string[]
  rows: Array<{ category: string; precision: number; recall: number; f1: number }>
  overall_accuracy: number
}

export interface TimeSliceIndexItem {
  name: string
  image: string
  matrix_download: { name: string; url: string }
  min: number
  max: number
  mean: number
  std: number
  value_range: [number, number] | number[]
}

export interface TimeSliceResult {
  label: string
  matrix_shape: [number, number] | number[]
  index_items: TimeSliceIndexItem[]
}

export interface TaskResult {
  headline: string
  map_layer: 'reconstruction' | 'classification' | 'index'
  metrics: Array<{ label: string; value: string }>
  task_semantics?:
    | 'completion'
    | 'reconstruction'
    | 'completion_reconstruction'
    | 'classification'
    | 'vegetation_index'
    | 'salinity_index'
  chart?: TaskResultChart
  input_sequence?: string[]
  input_dates?: string[]
  input_time_range?: string
  display_date?: string
  display_time_index?: string
  target_time?: string
  output_time_label?: string
  date_source?: 'metadata' | 'filename' | 'internal_index' | 'unavailable'
  date_note?: string
  generated_dates?: string[]
  timeline?: string[]
  legend?: Array<{ label: string; color: string }>
  distribution?: Array<{ label: string; value: number }>
  main_image?: string
  secondary_image?: string
  preview_image?: string
  overlay_image?: string
  before_image?: string
  after_image?: string
  reconstruction_image?: string
  reference_image?: string
  difference_image?: string
  comparison_panel?: string
  timeseries_panel?: string
  runtime_note?: string
  limitations?: string[]
  image_gallery?: Array<{ label: string; image: string }>
  classification_metrics_table?: ClassificationMetricsTable
  table_rows?: Array<Record<string, string | number>>
  time_slices?: TimeSliceResult[]
  matrix_preview?: string
  value_range?: Record<string, [number, number] | number[]>
  compatibility_warning?: string
  source_dataset_id?: string | null
  downloads: Array<{ name: string; url: string }>
}

export interface IndexQueryWindow {
  x_start: number
  x_end: number
  y_start: number
  y_end: number
  columns: number[]
  rows: number[]
  indices: Record<string, Array<Array<number | null>>>
}

export interface IndexQueryResponse {
  task_id: string
  time_label: string
  x: number
  y: number
  width: number
  height: number
  values: Record<string, number | null>
  window?: IndexQueryWindow | null
}

export interface TaskRecord {
  id: string
  model_family: ModelFamily
  task_type: string
  dataset_id: string
  model_version_id: string
  owner_username?: string | null
  status: 'queued' | 'running' | 'completed' | 'failed'
  progress: number
  created_at: string
  updated_at: string
  started_at?: string | null
  completed_at?: string | null
  duration_seconds?: number | null
  error_message?: string | null
  params: Record<string, any>
  logs: string[]
  result?: TaskResult
}

export interface MapLayerRecord extends TaskResult {
  id: string
  task_id: string
  model_family: ModelFamily
  task_type: string
  updated_at: string
}

export interface SystemRuntimeProbe {
  ready: boolean
  device?: string
  cuda_available?: boolean
  python?: string
  python_path?: string
  torch?: string
  error?: string
  missing_modules?: string[]
}

export interface SystemModelOverview {
  family: ModelFamily
  repo_path?: string
  official_repo: string
  paper: string
  weight_type: string
  weight_path: string
  device_strategy: string
  runtime_probe: SystemRuntimeProbe
  official_dataset: string
  local_demo_dataset: {
    kind: string
    description: string
    paths: string[]
    source?: string
  }
  input_format: string
  output_format: string
  published_effect: string
}

export interface AuthStoreInfo {
  backend: string
  relative_path: string | null
}

export interface SystemOverview {
  /** @deprecated use auth_store — kept for older builds */
  auth_config_path?: string
  auth_store: AuthStoreInfo
  accounts: UserProfile[]
  models: SystemModelOverview[]
  bootstrap_warning?: string
}

export interface HealthStatus {
  status: string
  timestamp: string
  backend: {
    ready: boolean
    service: string
  }
  frontend: {
    dist_path: string
    exists: boolean
    index_ready: boolean
  }
  storage: {
    upload_dir: string
    upload_dir_exists: boolean
    results_dir: string
    results_dir_exists: boolean
  }
  models: Record<
    'AnytimeFormer',
    {
      ready: boolean
      device?: string
      cuda_available?: boolean
      python?: string
      python_path?: string
      torch?: string
      error?: string
      missing_modules?: string[]
    }
  >
}

export interface DashboardSummary {
  region_name: string
  headline: string
  cards: Array<{ label: string; value: string; delta: string }>
  crop_mix: Array<{ label: string; value: number }>
  task_throughput: Array<{ label: string; value: number }>
  recent_tasks: TaskRecord[]
}

export interface AnalyticsPayload {
  totals: Array<{ label: string; value: string }>
  crop_distribution: Array<{ label: string; value: number }>
  runtime_bands: Array<{ label: string; value: number }>
  timeline_fill: Array<{ label: string; value: number }>
}

export interface UserCenterSummary {
  username: string
  role: 'admin' | 'user'
  task_total: number
  data_total: number
  completed_tasks: number
  failed_tasks: number
  recent_tasks: TaskRecord[]
  recent_data: UploadRecord[]
}
