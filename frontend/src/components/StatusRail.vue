<script setup lang="ts">
import { computed } from 'vue'
import type { TaskRecord } from '../types/api'

const props = defineProps<{
  tasks: TaskRecord[]
}>()

const runningCount = computed(() => props.tasks.filter((item) => item.status === 'running').length)
const queuedCount = computed(() => props.tasks.filter((item) => item.status === 'queued').length)
const completedCount = computed(() => props.tasks.filter((item) => item.status === 'completed').length)

const tagClass = (status: TaskRecord['status']) => {
  if (status === 'completed') return 'success'
  if (status === 'failed') return 'danger'
  if (status === 'running') return 'warning'
  return ''
}

const statusText = (status: TaskRecord['status']) => {
  if (status === 'completed') return '已完成'
  if (status === 'failed') return '失败'
  if (status === 'running') return '运行中'
  return '排队中'
}
</script>

<template>
  <aside class="status-rail hero-card">
    <div class="rail-head">
      <div class="eyebrow">运行态势</div>
      <h2>任务追踪看板</h2>
      <p>集中查看最新推理任务的状态、更新时间与进度。</p>
    </div>

    <div class="rail-summary">
      <article>
        <small>运行中</small>
        <strong>{{ runningCount }}</strong>
      </article>
      <article>
        <small>排队中</small>
        <strong>{{ queuedCount }}</strong>
      </article>
      <article>
        <small>已完成</small>
        <strong>{{ completedCount }}</strong>
      </article>
    </div>

    <div v-if="tasks.length" class="rail-list">
      <article v-for="task in tasks" :key="task.id" class="rail-item">
        <div class="rail-item-top">
          <strong>{{ task.model_family }}</strong>
          <span class="tag" :class="tagClass(task.status)">{{ statusText(task.status) }}</span>
        </div>
        <p>{{ task.task_type }}</p>
        <small>{{ task.updated_at }}</small>
        <div class="progress-track">
          <div class="progress-fill" :style="{ width: `${task.progress}%` }" />
        </div>
      </article>
    </div>

    <div v-else class="empty-state">
      <strong>暂无任务</strong>
      <p>提交推理任务后，这里会自动刷新状态。</p>
    </div>
  </aside>
</template>

<style scoped>
.status-rail {
  position: sticky;
  top: 18px;
  height: calc(100vh - 36px);
  padding: 20px;
  display: flex;
  flex-direction: column;
  gap: 18px;
  border-radius: 26px;
  overflow: hidden;
}

.status-rail::before {
  content: '';
  position: absolute;
  inset: 0;
  background:
    radial-gradient(circle at 80% 10%, rgba(49, 209, 255, 0.12), transparent 26%),
    linear-gradient(180deg, rgba(0, 0, 0, 0), rgba(0, 0, 0, 0.06));
  pointer-events: none;
}

.rail-head,
.rail-summary,
.rail-list,
.empty-state {
  position: relative;
  z-index: 1;
}

.rail-head h2 {
  margin: 12px 0 8px;
  font-family: 'Orbitron', 'Noto Sans SC', sans-serif;
  font-size: 28px;
}

.rail-head p {
  margin: 0;
  color: var(--text-soft);
}

.rail-summary {
  display: grid;
  gap: 10px;
}

.rail-summary article {
  min-height: 86px;
  padding: 14px 16px;
  border-radius: 18px;
  border: 1px solid rgba(95, 167, 255, 0.12);
  background:
    linear-gradient(90deg, rgba(10, 28, 48, 0.82), rgba(5, 18, 31, 0.78)),
    rgba(5, 18, 31, 0.78);
}

.rail-summary small,
.rail-summary strong {
  display: block;
}

.rail-summary small {
  color: var(--text-dim);
}

.rail-summary strong {
  margin-top: 10px;
  font-family: 'Orbitron', 'Noto Sans SC', sans-serif;
  font-size: 30px;
  color: #76e7ff;
}

.rail-list {
  display: grid;
  gap: 12px;
  overflow: auto;
  padding-right: 4px;
}

.rail-item {
  padding: 14px 16px;
  border-radius: 18px;
  border: 1px solid rgba(95, 167, 255, 0.12);
  background:
    linear-gradient(180deg, rgba(10, 28, 48, 0.74), rgba(6, 18, 32, 0.78)),
    rgba(6, 18, 32, 0.76);
}

.rail-item-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}

.rail-item p {
  margin: 10px 0 8px;
  color: var(--text-main);
}

.rail-item small {
  display: block;
  margin-bottom: 10px;
  color: var(--text-dim);
}

@media (max-width: 1480px) {
  .status-rail {
    position: relative;
    top: auto;
    height: auto;
  }

  .rail-summary {
    grid-template-columns: repeat(3, minmax(0, 1fr));
  }

  .rail-list {
    grid-template-columns: repeat(3, minmax(0, 1fr));
  }
}

@media (max-width: 920px) {
  .rail-summary,
  .rail-list {
    grid-template-columns: 1fr;
  }
}
</style>
