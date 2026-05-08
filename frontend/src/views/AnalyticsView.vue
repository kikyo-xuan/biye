<script setup lang="ts">
import { computed, onMounted, ref, watch } from 'vue'
import { useRoute } from 'vue-router'
import type { EChartsOption } from 'echarts'
import MapPanel from '../components/MapPanel.vue'
import EChartPanel from '../components/EChartPanel.vue'
import { fetchAnalytics, fetchMapLayers } from '../services/api'
import type { AnalyticsPayload, MapLayerRecord } from '../types/api'

const route = useRoute()
const analytics = ref<AnalyticsPayload | null>(null)
const layers = ref<MapLayerRecord[]>([])
const selectedLayerId = ref('')
const overlayOpacity = ref(78)

const cropOption = computed<EChartsOption>(() => ({
  tooltip: { trigger: 'axis' },
  grid: { left: 28, right: 18, top: 24, bottom: 28 },
  xAxis: {
    type: 'category',
    axisLabel: { color: '#A2B9D3' },
    axisLine: { lineStyle: { color: 'rgba(123, 176, 255, 0.18)' } },
    data: analytics.value?.crop_distribution.map((item) => item.label) ?? [],
  },
  yAxis: {
    type: 'value',
    axisLabel: { color: '#A2B9D3' },
    splitLine: { lineStyle: { color: 'rgba(123, 176, 255, 0.1)' } },
  },
  series: [
    {
      type: 'bar',
      itemStyle: { borderRadius: [8, 8, 0, 0], color: '#52D481' },
      data: analytics.value?.crop_distribution.map((item) => item.value) ?? [],
    },
  ],
}))

const runtimeOption = computed<EChartsOption>(() => ({
  radar: {
    indicator: analytics.value?.runtime_bands.map((item) => ({ name: item.label, max: 100 })) ?? [],
    splitLine: { lineStyle: { color: 'rgba(123, 176, 255, 0.12)' } },
    axisLine: { lineStyle: { color: 'rgba(123, 176, 255, 0.18)' } },
    splitArea: { areaStyle: { color: ['rgba(255,255,255,0.01)', 'rgba(255,255,255,0.03)'] } },
  },
  series: [
    {
      type: 'radar',
      data: [
        {
          value: analytics.value?.runtime_bands.map((item) => item.value) ?? [],
          areaStyle: { color: 'rgba(54, 211, 255, 0.2)' },
          lineStyle: { color: '#36D3FF' },
          itemStyle: { color: '#36D3FF' },
        },
      ],
    },
  ],
}))

const fillOption = computed<EChartsOption>(() => ({
  tooltip: { trigger: 'axis' },
  grid: { left: 28, right: 18, top: 20, bottom: 28 },
  xAxis: {
    type: 'category',
    axisLabel: { color: '#A2B9D3' },
    axisLine: { lineStyle: { color: 'rgba(123, 176, 255, 0.18)' } },
    data: analytics.value?.timeline_fill.map((item) => item.label) ?? [],
  },
  yAxis: {
    type: 'value',
    axisLabel: { color: '#A2B9D3' },
    splitLine: { lineStyle: { color: 'rgba(123, 176, 255, 0.1)' } },
  },
  series: [
    {
      type: 'line',
      smooth: true,
      areaStyle: { color: 'rgba(77, 131, 255, 0.16)' },
      lineStyle: { color: '#4D83FF', width: 3 },
      itemStyle: { color: '#36D3FF' },
      data: analytics.value?.timeline_fill.map((item) => item.value) ?? [],
    },
  ],
}))

const selectedLayer = computed(
  () => layers.value.find((item) => item.id === selectedLayerId.value) ?? layers.value[0] ?? null,
)
const activeOverlayImage = computed(() => {
  if (!selectedLayer.value) return null
  if (selectedLayer.value.map_layer !== 'classification') return null
  return selectedLayer.value.overlay_image ?? selectedLayer.value.preview_image ?? null
})

const mapMode = computed<'boundary' | 'reconstruction' | 'classification'>(() => {
  if (selectedLayer.value?.map_layer === 'reconstruction') return 'reconstruction'
  if (selectedLayer.value?.map_layer === 'classification') return 'classification'
  return 'boundary'
})

const mapTitle = computed(() => {
  if (!selectedLayer.value) return '研究区成果图'
  return `${selectedLayer.value.model_family} 成果图层`
})

const statusHeadline = computed(() => {
  if (!selectedLayer.value) return '请选择任务图层'
  return `${selectedLayer.value.model_family} · ${selectedLayer.value.task_type}`
})

const syncSelectedLayer = () => {
  const taskId = typeof route.query.taskId === 'string' ? route.query.taskId : ''
  const layerType = typeof route.query.layer === 'string' ? route.query.layer : ''

  let next = null
  if (taskId) {
    next = layers.value.find((item) => item.task_id === taskId) ?? null
  }
  if (!next && layerType) {
    next = layers.value.find((item) => item.map_layer === layerType) ?? null
  }
  if (!next) {
    next = layers.value.find((item) => item.id === selectedLayerId.value) ?? layers.value[0] ?? null
  }

  selectedLayerId.value = next?.id ?? ''
}

watch([layers, () => route.query.taskId, () => route.query.layer], syncSelectedLayer, {
  immediate: true,
})

onMounted(async () => {
  analytics.value = await fetchAnalytics()
  layers.value = await fetchMapLayers()
  syncSelectedLayer()
})
</script>

<template>
  <div class="app-page analytics-page">
    <section class="hero-card analytics-banner">
      <div>
        <div class="eyebrow">成果会商屏</div>
        <h1>卫星地图与成果联动</h1>
        <p class="page-subtitle">集中查看重建图层、耕地识别结果、叠加透明度和统计信息。</p>
      </div>
      <div class="banner-tags">
        <span>模式：地图联动</span>
        <span>显示：成果叠加</span>
        <span>分析：统计图表</span>
      </div>
    </section>

    <section class="card-grid three-col">
      <article v-for="card in analytics?.totals ?? []" :key="card.label" class="surface-card metric-card">
        <small>{{ card.label }}</small>
        <strong>{{ card.value }}</strong>
      </article>
    </section>

    <section class="analytics-layout">
      <MapPanel
        :title="mapTitle"
        :mode="mapMode"
        :overlay-image="activeOverlayImage"
        :overlay-opacity="overlayOpacity / 100"
      />

      <section class="surface-card layer-panel">
        <div class="eyebrow">成果控制台</div>
        <h2>{{ statusHeadline }}</h2>
        <p class="muted">选择任务后可直接查看图层叠加、指标与下载结果。</p>

        <div v-if="layers.length" class="layer-list">
          <button
            v-for="item in layers"
            :key="item.id"
            class="layer-chip"
            :class="{ active: item.id === selectedLayer?.id }"
            @click="selectedLayerId = item.id"
          >
            <strong>{{ item.model_family }}</strong>
            <span>{{ item.task_type }}</span>
            <small>{{ item.updated_at }}</small>
          </button>
        </div>

        <div v-if="selectedLayer" class="layer-detail">
          <div class="opacity-row">
            <label for="overlayOpacity">图层透明度</label>
            <input id="overlayOpacity" v-model="overlayOpacity" type="range" min="20" max="100" />
            <span>{{ overlayOpacity }}%</span>
          </div>

          <div class="metrics-grid">
            <article v-for="metric in selectedLayer.metrics" :key="metric.label" class="metric-card compact">
              <small>{{ metric.label }}</small>
              <strong>{{ metric.value }}</strong>
            </article>
          </div>

          <div v-if="selectedLayer.timeline?.length" class="timeline-row">
            <span v-for="item in selectedLayer.timeline" :key="item">{{ item }}</span>
          </div>

          <div v-if="selectedLayer.legend?.length" class="legend-grid">
            <article v-for="item in selectedLayer.legend" :key="item.label" class="legend-item">
              <span class="swatch" :style="{ background: item.color }" />
              <div>
                <strong>{{ item.label }}</strong>
                <p>图层图例</p>
              </div>
            </article>
          </div>

          <div v-if="selectedLayer.distribution?.length" class="distribution-list">
            <article v-for="entry in selectedLayer.distribution" :key="entry.label" class="distribution-item">
              <strong>{{ entry.label }}</strong>
              <span>{{ entry.value }}%</span>
            </article>
          </div>

          <div class="action-row download-row">
            <a
              v-for="item in selectedLayer.downloads"
              :key="item.url"
              class="button-secondary"
              :href="item.url"
              target="_blank"
              rel="noreferrer"
            >
              {{ item.name }}
            </a>
          </div>
        </div>

        <div v-else class="empty-state">
          <strong>暂无可用成果</strong>
          <p>请先完成一次模型任务。</p>
        </div>
      </section>
    </section>

    <section class="card-grid three-col">
      <EChartPanel title="识别面积统计" subtitle="按当前研究区识别结果汇总" :option="cropOption" />
      <EChartPanel title="运行耗时分布" subtitle="任务各阶段耗时占比" :option="runtimeOption" />
      <EChartPanel title="时间覆盖趋势" subtitle="重建时间轴连续性示意" :option="fillOption" />
    </section>
  </div>
</template>

<style scoped>
.analytics-page {
  gap: 20px;
}

.analytics-banner {
  padding: 24px 28px;
  display: flex;
  justify-content: space-between;
  gap: 18px;
  align-items: center;
}

.banner-tags {
  display: flex;
  gap: 10px;
  flex-wrap: wrap;
  justify-content: flex-end;
}

.banner-tags span {
  min-height: 34px;
  padding: 0 14px;
  display: inline-flex;
  align-items: center;
  border-radius: 999px;
  border: 1px solid rgba(95, 167, 255, 0.14);
  background: rgba(8, 23, 40, 0.74);
  color: #cfe8ff;
  font-size: 13px;
}

.analytics-layout {
  display: grid;
  gap: 18px;
  grid-template-columns: minmax(0, 1.22fr) minmax(330px, 410px);
  align-items: stretch;
}

.layer-panel h2 {
  margin: 12px 0 8px;
  font-family: 'Orbitron', 'Noto Sans SC', sans-serif;
  font-size: 26px;
}

.layer-list {
  display: grid;
  gap: 10px;
  margin-top: 18px;
}

.layer-chip {
  display: grid;
  gap: 4px;
  justify-items: start;
  width: 100%;
  padding: 16px;
  border-radius: 16px;
  border: 1px solid rgba(95, 167, 255, 0.12);
  background: rgba(255, 255, 255, 0.04);
  color: var(--text-main);
  text-align: left;
  transition:
    transform 0.18s ease,
    border-color 0.18s ease,
    background 0.18s ease;
}

.layer-chip.active {
  border-color: rgba(54, 211, 255, 0.3);
  background: linear-gradient(90deg, rgba(54, 211, 255, 0.12), rgba(77, 131, 255, 0.1));
}

.layer-chip span,
.layer-chip small {
  color: var(--text-soft);
}

.layer-detail {
  margin-top: 18px;
}

.opacity-row {
  display: grid;
  grid-template-columns: auto 1fr auto;
  gap: 12px;
  align-items: center;
}

.metrics-grid {
  display: grid;
  gap: 12px;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  margin-top: 16px;
}

.metric-card.compact {
  padding: 14px 16px;
  border-radius: 14px;
  border: 1px solid rgba(95, 167, 255, 0.12);
  background: rgba(255, 255, 255, 0.04);
}

.metric-card.compact strong {
  font-size: 22px;
}

.timeline-row {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  margin-top: 16px;
}

.timeline-row span {
  padding: 8px 12px;
  border-radius: 999px;
  border: 1px solid rgba(95, 167, 255, 0.12);
  background: rgba(255, 255, 255, 0.04);
}

.legend-grid,
.distribution-list {
  display: grid;
  gap: 10px;
  margin-top: 16px;
}

.legend-item,
.distribution-item {
  display: flex;
  justify-content: space-between;
  gap: 12px;
  align-items: center;
  padding: 12px 14px;
  border-radius: 14px;
  border: 1px solid rgba(95, 167, 255, 0.12);
  background: rgba(255, 255, 255, 0.04);
}

.legend-item {
  justify-content: flex-start;
}

.legend-item p {
  margin: 4px 0 0;
  color: var(--text-soft);
}

.swatch {
  width: 18px;
  height: 18px;
  border-radius: 6px;
}

.download-row {
  margin-top: 16px;
}

@media (max-width: 1280px) {
  .analytics-layout {
    grid-template-columns: 1fr;
  }
}

@media (max-width: 920px) {
  .analytics-banner {
    flex-direction: column;
    align-items: flex-start;
  }

  .banner-tags {
    justify-content: flex-start;
  }

  .metrics-grid,
  .opacity-row {
    grid-template-columns: 1fr;
  }
}
</style>
