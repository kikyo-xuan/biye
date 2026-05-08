<script setup lang="ts">
import { onBeforeUnmount, onMounted, ref, watch } from 'vue'
import * as echarts from 'echarts'
import type { EChartsOption } from 'echarts'

const props = defineProps<{
  title: string
  subtitle?: string
  option: EChartsOption
}>()

const chartEl = ref<HTMLDivElement | null>(null)
let chart: echarts.ECharts | undefined
let resizeHandler: (() => void) | undefined

const isOptionReady = () => {
  const series = Array.isArray(props.option.series) ? props.option.series : []
  const usesRadar = series.some((item) => item && typeof item === 'object' && item.type === 'radar')
  if (!usesRadar) {
    return true
  }

  const radar = props.option.radar
  if (!radar || Array.isArray(radar)) {
    return false
  }

  return Array.isArray(radar.indicator) && radar.indicator.length > 0
}

const renderChart = () => {
  if (!chartEl.value) return
  if (!isOptionReady()) return
  if (!chart) {
    chart = echarts.init(chartEl.value)
  }
  chart.setOption(props.option, true)
}

onMounted(() => {
  renderChart()
  resizeHandler = () => chart?.resize()
  window.addEventListener('resize', resizeHandler)
})

watch(
  () => props.option,
  () => renderChart(),
  { deep: true },
)

onBeforeUnmount(() => {
  if (resizeHandler) {
    window.removeEventListener('resize', resizeHandler)
  }
  chart?.dispose()
})
</script>

<template>
  <section class="surface-card chart-card">
    <div class="chart-head">
      <div class="chart-tag">{{ title }}</div>
      <p v-if="subtitle">{{ subtitle }}</p>
    </div>
    <div ref="chartEl" class="chart-body" />
  </section>
</template>

<style scoped>
.chart-card {
  min-height: 310px;
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.chart-tag {
  display: inline-flex;
  align-items: center;
  min-height: 34px;
  padding: 0 14px;
  border-radius: 10px;
  border: 1px solid rgba(86, 178, 255, 0.18);
  background: rgba(13, 41, 69, 0.72);
  color: #dff4ff;
  font-family: 'Orbitron', 'Noto Sans SC', sans-serif;
  font-size: 16px;
  letter-spacing: 0.06em;
}

.chart-head p {
  margin: 10px 0 0;
  color: var(--text-soft);
  font-size: 13px;
}

.chart-body {
  min-height: 236px;
  flex: 1;
}
</style>
