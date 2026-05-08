import type { RouteLocationRaw } from 'vue-router'
import type { TaskRecord } from '../types/api'

export const isAnytimeCompletionTask = (taskType?: string | null) => taskType === '影像补全'
export const isAnytimeCombinedTask = (taskType?: string | null) =>
  taskType === '补全 + 重建' || taskType === '补全+重建'
export const isAnytimeReconstructionTask = (taskType?: string | null) => taskType === '时序重建'

export const resolveAnytimeDetailPath = (taskType?: string | null) => {
  if (isAnytimeCompletionTask(taskType)) return '/image-completion'
  if (isAnytimeReconstructionTask(taskType)) return '/temporal-reconstruction'
  return '/anytimeformer'
}

export const resolveTaskDetailRoute = (
  task: Pick<TaskRecord, 'id' | 'model_family' | 'task_type'>,
): RouteLocationRaw => ({
  path: '/task-detail',
  query: { taskId: task.id },
})
