<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import Feature from 'ol/Feature'
import Polygon from 'ol/geom/Polygon'
import Map from 'ol/Map'
import View from 'ol/View'
import ImageLayer from 'ol/layer/Image'
import TileLayer from 'ol/layer/Tile'
import VectorLayer from 'ol/layer/Vector'
import { fromLonLat, get as getProjection, transformExtent } from 'ol/proj'
import ImageStatic from 'ol/source/ImageStatic'
import VectorSource from 'ol/source/Vector'
import XYZ from 'ol/source/XYZ'
import { Fill, Stroke, Style, Text } from 'ol/style'
import mapFallback from '../assets/map-fallback.png'

interface PlotDetail {
  id: string
  name: string
  category: string
  elevation: string
  area: string
  ndvi: string
}

const props = withDefaults(
  defineProps<{
    mode?: 'boundary' | 'reconstruction' | 'classification'
    title?: string
    overlayImage?: string | null
    overlayOpacity?: number
  }>(),
  {
    mode: 'boundary',
    title: '研究区地图',
    overlayImage: null,
    overlayOpacity: 0.72,
  },
)

const emit = defineEmits<{
  (event: 'plotSelect', detail: PlotDetail): void
}>()

const mapEl = ref<HTMLDivElement | null>(null)
const currentPlot = ref<PlotDetail | null>(null)

let map: Map | undefined
let plotLayer: VectorLayer<VectorSource> | undefined
let boundaryLayer: VectorLayer<VectorSource> | undefined
let overlayLayer: ImageLayer<ImageStatic> | undefined
let resizeObserver: ResizeObserver | undefined

const plots: PlotDetail[] = [
  { id: 'plot-01', name: '区块 A1', category: '耕地地块', elevation: '118 m', area: '82 公顷', ndvi: '0.78' },
  { id: 'plot-02', name: '区块 A2', category: '耕地地块', elevation: '116 m', area: '73 公顷', ndvi: '0.74' },
  { id: 'plot-03', name: '区块 B1', category: '耕地地块', elevation: '121 m', area: '69 公顷', ndvi: '0.81' },
  { id: 'plot-04', name: '区块 B2', category: '耕地地块', elevation: '114 m', area: '91 公顷', ndvi: '0.72' },
]

const polygonSets = [
  [
    [129.533, 46.73],
    [129.545, 46.73],
    [129.545, 46.739],
    [129.533, 46.739],
    [129.533, 46.73],
  ],
  [
    [129.546, 46.728],
    [129.557, 46.728],
    [129.557, 46.737],
    [129.546, 46.737],
    [129.546, 46.728],
  ],
  [
    [129.534, 46.718],
    [129.545, 46.718],
    [129.545, 46.727],
    [129.534, 46.727],
    [129.534, 46.718],
  ],
  [
    [129.547, 46.716],
    [129.559, 46.716],
    [129.559, 46.726],
    [129.547, 46.726],
    [129.547, 46.716],
  ],
]

const studyBoundary = [
  [129.531, 46.714],
  [129.562, 46.714],
  [129.562, 46.741],
  [129.531, 46.741],
  [129.531, 46.714],
]

const studyExtent = transformExtent([129.531, 46.714, 129.562, 46.741], 'EPSG:4326', 'EPSG:3857')
const timeLabel = computed(() =>
  new Date().toLocaleString('zh-CN', {
    year: 'numeric',
    month: 'numeric',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  }),
)

const plotStyle = (plot: PlotDetail, active = false) => {
  const palette: Record<string, string> = {
    'plot-01': 'rgba(82, 212, 129, 0.16)',
    'plot-02': 'rgba(58, 195, 255, 0.16)',
    'plot-03': 'rgba(246, 205, 92, 0.16)',
    'plot-04': 'rgba(120, 169, 255, 0.16)',
  }

  return new Style({
    fill: new Fill({
      color: props.overlayImage ? 'rgba(0, 0, 0, 0)' : palette[plot.id] ?? 'rgba(82, 212, 129, 0.16)',
    }),
    stroke: new Stroke({
      color: active ? '#FFFFFF' : '#F5D56A',
      width: active ? 3.4 : 2.2,
    }),
    text: new Text({
      text: `${plot.name}`,
      fill: new Fill({ color: '#FFFFFF' }),
      stroke: new Stroke({ color: 'rgba(8, 18, 31, 0.88)', width: 4 }),
      font: '700 13px "Noto Sans SC"',
      offsetY: -4,
    }),
  })
}

const outlineStyle = () =>
  new Style({
    fill: new Fill({ color: 'rgba(0, 0, 0, 0)' }),
    stroke: new Stroke({
      color: '#67D6FF',
      width: 3,
    }),
  })

const buildBoundaryLayer = () => {
  const source = new VectorSource()
  source.addFeature(
    new Feature({
      geometry: new Polygon([studyBoundary.map(([lon, lat]) => fromLonLat([lon, lat]))]),
    }),
  )

  if (boundaryLayer) {
    boundaryLayer.setSource(source)
    return
  }

  boundaryLayer = new VectorLayer({
    source,
    zIndex: 4,
    style: outlineStyle(),
  })
}

const buildPlotLayer = () => {
  const source = new VectorSource()

  plots.forEach((plot, index) => {
    const feature = new Feature({
      geometry: new Polygon([polygonSets[index].map(([lon, lat]) => fromLonLat([lon, lat]))]),
      plotId: plot.id,
    })
    feature.setStyle(plotStyle(plot))
    source.addFeature(feature)
  })

  if (plotLayer) {
    plotLayer.setSource(source)
    refreshFeatureStyles()
    return
  }

  plotLayer = new VectorLayer({
    source,
    zIndex: 5,
  })
}

const syncOverlay = () => {
  if (!map) return

  if (!props.overlayImage) {
    if (overlayLayer) {
      map.removeLayer(overlayLayer)
      overlayLayer = undefined
    }
    return
  }

  const source = new ImageStatic({
    url: props.overlayImage,
    imageExtent: studyExtent,
    projection: getProjection('EPSG:3857') ?? undefined,
    crossOrigin: 'anonymous',
  })

  if (!overlayLayer) {
    overlayLayer = new ImageLayer({
      source,
      opacity: props.overlayOpacity,
      zIndex: 3,
    })
    map.addLayer(overlayLayer)
    return
  }

  overlayLayer.setSource(source)
  overlayLayer.setOpacity(props.overlayOpacity)
}

const refreshFeatureStyles = () => {
  const features = plotLayer?.getSource()?.getFeatures() ?? []
  features.forEach((feature, index) => {
    feature.setStyle(plotStyle(plots[index], currentPlot.value?.id === plots[index].id))
  })
}

const initMap = () => {
  if (!mapEl.value) return

  buildBoundaryLayer()
  buildPlotLayer()

  map = new Map({
    target: mapEl.value,
    layers: [
      new TileLayer({
        source: new XYZ({
          url: 'https://services.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
          attributions: 'Tiles © Esri',
          crossOrigin: 'anonymous',
        }),
        zIndex: 0,
      }),
      boundaryLayer as VectorLayer<VectorSource>,
      plotLayer as VectorLayer<VectorSource>,
    ],
    view: new View({
      center: fromLonLat([129.546, 46.728]),
      zoom: 13.2,
      minZoom: 11,
      maxZoom: 18,
    }),
  })

  syncOverlay()
  window.setTimeout(() => map?.updateSize(), 80)

  resizeObserver = new ResizeObserver(() => {
    map?.updateSize()
  })
  resizeObserver.observe(mapEl.value)

  map.on('singleclick', (event) => {
    map?.forEachFeatureAtPixel(event.pixel, (feature) => {
      const plotId = feature.get('plotId')
      if (!plotId) return false
      currentPlot.value = plots.find((plot) => plot.id === plotId) ?? null
      refreshFeatureStyles()
      if (currentPlot.value) {
        emit('plotSelect', currentPlot.value)
      }
      return true
    })
  })
}

watch(
  () => props.mode,
  () => {
    buildPlotLayer()
    refreshFeatureStyles()
  },
)

watch(
  () => props.overlayImage,
  () => {
    buildPlotLayer()
    syncOverlay()
    refreshFeatureStyles()
  },
)

watch(
  () => props.overlayOpacity,
  () => {
    overlayLayer?.setOpacity(props.overlayOpacity)
  },
)

onMounted(initMap)

onBeforeUnmount(() => {
  resizeObserver?.disconnect()
  if (map && overlayLayer) {
    map.removeLayer(overlayLayer)
  }
  map?.setTarget(undefined)
})
</script>

<template>
  <section class="hero-card map-card">
    <div class="map-head">
      <div>
        <div class="eyebrow">遥感地图</div>
        <h3>{{ title }}</h3>
      </div>
      <div class="map-tags">
        <div class="tag">
          {{
            props.mode === 'classification'
              ? '分类图层'
              : props.mode === 'reconstruction'
                ? '重建图层'
                : '研究区边界'
          }}
        </div>
        <div v-if="props.overlayImage" class="tag success">成果叠加</div>
      </div>
    </div>

    <div class="map-canvas-shell">
      <img :src="mapFallback" alt="研究区底图" class="map-fallback-image" />
      <div ref="mapEl" class="map-body" />
    </div>

    <div class="map-status">
      <div>
        <small>坐标</small>
        <strong>129.546°E / 46.728°N</strong>
      </div>
      <div>
        <small>时间</small>
        <strong>{{ timeLabel }}</strong>
      </div>
    </div>

    <div class="region-chip">
      <span>研究区</span>
      <strong>友谊农场</strong>
    </div>

    <div v-if="currentPlot" class="map-floating">
      <strong>{{ currentPlot.name }}</strong>
      <p>{{ currentPlot.category }}</p>
      <p>面积：{{ currentPlot.area }}</p>
      <p>高程：{{ currentPlot.elevation }}</p>
      <p>NDVI：{{ currentPlot.ndvi }}</p>
    </div>
  </section>
</template>

<style scoped>
.map-card {
  position: relative;
  padding: 16px;
  overflow: hidden;
}

.map-card::after {
  content: '';
  position: absolute;
  inset: 0;
  border-radius: inherit;
  box-shadow: inset 0 0 0 1px rgba(62, 208, 255, 0.04);
  pointer-events: none;
}

.map-head {
  position: relative;
  z-index: 2;
  display: flex;
  justify-content: space-between;
  gap: 16px;
  align-items: center;
  margin-bottom: 12px;
}

.map-head h3 {
  margin: 10px 0 0;
  font-size: 24px;
  font-family: 'Orbitron', 'Noto Sans SC', sans-serif;
}

.map-tags {
  display: flex;
  gap: 8px;
  align-items: center;
  flex-wrap: wrap;
}

.map-body {
  position: absolute;
  inset: 0;
  min-height: 520px;
}

.map-canvas-shell {
  position: relative;
  min-height: 520px;
  border-radius: 18px;
  overflow: hidden;
  border: 1px solid rgba(95, 167, 255, 0.14);
  background: rgba(7, 18, 32, 0.9);
}

.map-fallback-image {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  object-fit: cover;
  opacity: 0.98;
  filter: saturate(1.04) contrast(1.02);
}

.map-status {
  position: absolute;
  left: 28px;
  top: 92px;
  z-index: 2;
  display: grid;
  gap: 10px;
}

.map-status > div,
.region-chip,
.map-floating {
  padding: 12px 14px;
  border-radius: 12px;
  border: 1px solid rgba(95, 167, 255, 0.16);
  background: rgba(6, 18, 32, 0.74);
  backdrop-filter: blur(10px);
}

.map-status small,
.region-chip span {
  display: block;
  color: var(--text-dim);
}

.map-status strong,
.region-chip strong {
  display: block;
  margin-top: 4px;
}

.region-chip {
  position: absolute;
  right: 28px;
  top: 92px;
  z-index: 2;
}

.map-floating {
  position: absolute;
  right: 28px;
  bottom: 28px;
  z-index: 2;
  min-width: 220px;
}

.map-floating strong {
  display: block;
  margin-bottom: 8px;
}

.map-floating p {
  margin: 4px 0 0;
  color: var(--text-soft);
}

@media (max-width: 860px) {
  .map-body,
  .map-canvas-shell {
    min-height: 420px;
  }

  .map-status,
  .region-chip,
  .map-floating {
    position: static;
    margin-top: 12px;
  }
}
</style>
