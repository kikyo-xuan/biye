<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { deleteData, fetchData, uploadFiles } from '../services/api'
import type { UploadRecord } from '../types/api'

const uploads = ref<UploadRecord[]>([])
const uploadType = ref('sentinel_timeseries')
const selectedFiles = ref<File[]>([])
const uploading = ref(false)
const statusMessage = ref('')
const statusTone = ref<'success' | 'warning' | 'danger'>('success')

const selectedNames = computed(() => selectedFiles.value.map((file) => file.name))
const uploadTypeOptions = [
  { value: 'sentinel_timeseries', label: 'AnytimeFormer 时序输入' },
  { value: 'raster_scene', label: '遥感影像栅格' },
  { value: 'vector_label', label: '标签/矢量数据' },
  { value: 'gee_boundary', label: '研究区边界' },
]

const refreshUploads = async () => {
  try {
    uploads.value = await fetchData()
  } catch (error) {
    statusTone.value = 'danger'
    statusMessage.value = '数据中心加载失败，请检查后端服务。'
    console.error(error)
  }
}

const onFileChange = (event: Event) => {
  const target = event.target as HTMLInputElement
  selectedFiles.value = Array.from(target.files ?? [])
}

const submitUpload = async () => {
  if (!selectedFiles.value.length) {
    statusTone.value = 'warning'
    statusMessage.value = '请先选择需要上传的文件。'
    return
  }

  uploading.value = true
  statusMessage.value = ''
  try {
    await uploadFiles(selectedFiles.value, uploadType.value)
    selectedFiles.value = []
    statusTone.value = 'success'
    statusMessage.value = '上传成功，系统已完成基础校验。'
    await refreshUploads()
  } catch (error) {
    statusTone.value = 'danger'
    statusMessage.value = '上传失败，请检查后端服务、文件后缀或数据结构。'
    console.error(error)
  } finally {
    uploading.value = false
  }
}

const removeData = async (item: UploadRecord) => {
  if (!window.confirm(`确认删除数据“${item.filename}”吗？`)) return
  try {
    await deleteData(item.id)
    statusTone.value = 'success'
    statusMessage.value = '数据已删除。'
    await refreshUploads()
  } catch (error) {
    statusTone.value = 'danger'
    statusMessage.value = '删除数据失败，请检查权限或稍后重试。'
    console.error(error)
  }
}

onMounted(refreshUploads)
</script>

<template>
  <div class="app-page">
    <section class="page-header">
      <div>
        <div class="eyebrow">数据中心</div>
        <h1>数据接入与数据管理</h1>
        <p class="page-subtitle">
          用户上传的数据会统一进入数据中心；进入各功能页面后，系统会在输入区即时显示模块级数据校验，再决定是否允许提交任务。
        </p>
      </div>
      <button class="button-ghost" :disabled="uploading" @click="refreshUploads">
        刷新台账
      </button>
    </section>

    <section class="card-grid two-col">
      <article class="surface-card intake-card">
        <div class="eyebrow">上传入口</div>
        <h2 class="section-title">新增数据</h2>

        <div class="form-grid">
          <div class="form-field">
            <label for="uploadType">上传类型</label>
            <select id="uploadType" v-model="uploadType">
              <option v-for="item in uploadTypeOptions" :key="item.value" :value="item.value">{{ item.label }}</option>
            </select>
          </div>
          <div class="form-field">
            <label for="files">文件选择</label>
            <input id="files" type="file" multiple @change="onFileChange" />
          </div>
        </div>

        <div class="upload-drop">
          <strong>本轮已选 {{ selectedFiles.length }} 个文件</strong>
          <p>
            建议按功能准备数据：AnytimeFormer 使用结构化时序包；作物分类和指数模块优先使用 GeoTIFF；训练标签与研究区边界单独上传。
          </p>
          <ul v-if="selectedNames.length" class="selected-list">
            <li v-for="name in selectedNames" :key="name">{{ name }}</li>
          </ul>
        </div>

        <div class="action-row">
          <button class="button-primary" :disabled="uploading || !selectedFiles.length" @click="submitUpload">
            {{ uploading ? '上传中...' : '开始上传' }}
          </button>
          <span v-if="statusMessage" class="status-note" :class="statusTone">{{ statusMessage }}</span>
        </div>
      </article>

      <article class="surface-card">
        <div class="eyebrow">接入规则</div>
        <h2 class="section-title">模型输入说明</h2>

        <div class="guide-list">
          <article class="guide-item">
            <strong>AnytimeFormer</strong>
            <p>优先上传预处理 zip，包内需要同时包含 HDF/H5 和参考 TIF；影像补全与时序重建都从这里选数据。</p>
          </article>
          <article class="guide-item">
            <strong>作物分类 / 指数模块</strong>
            <p>优先上传 GeoTIFF 栅格、标签栅格或研究区边界；派生结果也会自动回写到数据中心，供植被指数和盐碱指数继续使用。</p>
          </article>
          <article class="guide-item">
            <strong>校验结果</strong>
            <p>数据中心会记录波段信息、时间范围、校验状态和可兼容模块；每个功能页在选择输入数据后还会即时再做一次模块级校验。</p>
          </article>
        </div>
      </article>
    </section>

    <section class="surface-card">
      <div class="page-header">
        <div>
          <div class="eyebrow">数据台账</div>
          <h2 class="section-title">已接入数据</h2>
        </div>
      </div>

      <div class="table-shell">
        <table>
          <thead>
            <tr>
              <th>文件名</th>
              <th>类型</th>
              <th>大小</th>
              <th>状态</th>
              <th>上传时间</th>
              <th>可用模块</th>
              <th>校验结果</th>
              <th>操作</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="item in uploads" :key="item.id">
              <td>{{ item.filename }}</td>
              <td>{{ item.upload_type }}</td>
              <td>{{ item.size_kb }} KB</td>
              <td>
                <span class="tag" :class="item.status === 'ready' ? 'success' : 'warning'">
                  {{ item.status === 'ready' ? '可用' : '需确认' }}
                </span>
              </td>
              <td>{{ item.created_at }}</td>
              <td class="validation-cell">
                <span>{{ item.metadata?.compatible_modules?.join('、') || '待判定' }}</span>
                <span>{{ item.metadata?.dataset_summary || '未提供样本说明' }}</span>
              </td>
              <td class="validation-cell">
                <span>{{ item.validation.projection }}</span>
                <span>{{ item.validation.roi }}</span>
                <span>{{ item.validation.time_window }}</span>
                <span>{{ item.validation.bands }}</span>
              </td>
              <td>
                <button class="button-ghost compact-button" @click="removeData(item)">删除</button>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>
  </div>
</template>

<style scoped>
.section-title {
  margin: 10px 0 0;
  font-family: 'Orbitron', 'Noto Sans SC', sans-serif;
  font-size: 26px;
}

.upload-drop {
  margin: 18px 0;
  padding: 22px;
  border-radius: 22px;
  border: 1px dashed rgba(123, 176, 255, 0.22);
  background: rgba(255, 255, 255, 0.04);
}

.upload-drop p {
  margin: 8px 0 0;
  color: var(--text-soft);
}

.selected-list {
  margin: 14px 0 0;
  padding-left: 18px;
  color: var(--text-soft);
}

.selected-list li + li {
  margin-top: 6px;
}

.guide-list,
.validation-cell {
  display: grid;
  gap: 12px;
}

.guide-item {
  padding: 16px;
  border-radius: 18px;
  border: 1px solid rgba(123, 176, 255, 0.12);
  background: rgba(255, 255, 255, 0.04);
}

.guide-item p {
  margin: 8px 0 0;
  color: var(--text-soft);
}

.status-note.success {
  color: #6ef2a1;
}

.status-note.warning {
  color: #f3ce70;
}

.status-note.danger {
  color: #ff8b8b;
}

.compact-button {
  min-height: 36px;
  padding-inline: 12px;
}
</style>
