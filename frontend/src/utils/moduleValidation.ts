import type { UploadRecord } from '../types/api'

export type ValidationTone = 'success' | 'warning' | 'danger'

export interface ModuleValidationItem {
  label: string
  detail: string
  tone: ValidationTone
  blocking?: boolean
}

export interface ModuleValidationSummary {
  title: string
  description: string
  tone: ValidationTone
  canSubmit: boolean
  items: ModuleValidationItem[]
}

const dangerKeywords = ['不存在', '失败', '异常', '错误', '不符合', '无法', '缺失']
const warningKeywords = ['待确认', '未检测', '人工复核', '待提供', '待补充', '无时间维', '需确认']

export const createValidationItem = (
  label: string,
  detail: string,
  tone: ValidationTone,
  blocking = false,
): ModuleValidationItem => ({
  label,
  detail,
  tone,
  blocking,
})

export const createRuleValidationItem = (
  label: string,
  passed: boolean,
  successDetail: string,
  failureDetail: string,
  blocking = true,
): ModuleValidationItem =>
  createValidationItem(label, passed ? successDetail : failureDetail, passed ? 'success' : 'danger', blocking)

export const inferValidationTone = (detail?: string | null): ValidationTone => {
  if (!detail) return 'warning'
  if (dangerKeywords.some((keyword) => detail.includes(keyword))) return 'danger'
  if (warningKeywords.some((keyword) => detail.includes(keyword))) return 'warning'
  return 'success'
}

export const buildModuleValidationSummary = ({
  moduleName,
  upload,
  extraItems = [],
  emptyDescription = '请先选择输入数据，系统会在这里显示当前模块的结构与适配校验结果。',
}: {
  moduleName: string
  upload: UploadRecord | null
  extraItems?: ModuleValidationItem[]
  emptyDescription?: string
}): ModuleValidationSummary => {
  if (!upload) {
    return {
      title: '待选择输入数据',
      description: emptyDescription,
      tone: 'warning',
      canSubmit: false,
      items: [],
    }
  }

  const compatibleModules = upload.metadata?.compatible_modules || []
  const moduleMatched = compatibleModules.includes(moduleName)
  const items: ModuleValidationItem[] = [
    createValidationItem(
      '基础结构',
      upload.status === 'ready' ? '数据中心基础校验已通过，可进入当前功能。' : '该数据仍处于待确认状态，请先回数据接入页处理。',
      upload.status === 'ready' ? 'success' : 'danger',
      true,
    ),
    createValidationItem(
      '模块适配',
      moduleMatched ? `当前数据已标记为“${moduleName}”可用输入。` : `当前数据未标记为“${moduleName}”可用输入。`,
      moduleMatched ? 'success' : 'danger',
      true,
    ),
    createValidationItem('投影 / 坐标', upload.validation?.projection || '未提供投影信息', inferValidationTone(upload.validation?.projection)),
    createValidationItem('时间维', upload.validation?.time_window || '未提供时间信息', inferValidationTone(upload.validation?.time_window)),
    createValidationItem('研究区 / 范围', upload.validation?.roi || '未提供范围信息', inferValidationTone(upload.validation?.roi)),
    createValidationItem('波段 / 结构', upload.validation?.bands || '未提供结构说明', inferValidationTone(upload.validation?.bands)),
    ...extraItems,
  ]

  const blockingIssues = items.filter((item) => item.blocking && item.tone !== 'success')
  const hasWarnings = items.some((item) => item.tone === 'warning')
  const tone: ValidationTone = blockingIssues.length ? 'danger' : hasWarnings ? 'warning' : 'success'

  let description = `${upload.filename} 的当前校验摘要已更新。`
  if (blockingIssues.length) {
    description = `当前仍有 ${blockingIssues.length} 项阻断问题，处理后才能提交任务。`
  } else if (hasWarnings) {
    description = '当前数据可以提交，但建议先阅读黄色提示项再继续。'
  } else {
    description = '当前数据已通过模块级校验，可以直接提交任务。'
  }

  return {
    title: tone === 'success' ? '数据校验通过' : tone === 'warning' ? '数据校验通过，建议复核' : '数据校验未通过',
    description,
    tone,
    canSubmit: blockingIssues.length === 0,
    items,
  }
}
