<script setup lang="ts">
import IndexTaskWorkbench from '../components/IndexTaskWorkbench.vue'

const config = {
  modelFamily: 'VegetationIndex',
  taskType: '植被覆盖指数',
  title: '植被覆盖指数',
  subtitle: '计算 NDVI / EVI 时序曲线，支持单时间点图像查看、矩阵下载和像元悬停 / 点击查询。',
  formulas: ['NDVI = (NIR - Red) / (NIR + Red)', 'EVI = 2.5 * (NIR - Red) / (NIR + 6 * Red - 7.5 * Blue + 1)'],
  colorGuide: '可视化颜色遵循“低值棕 / 黄，高值翠绿 / 深绿”的语义，高值表示长势更好。',
  valueSemantics: '植被指数属于正向指标，数值越高通常表示植被覆盖更好、长势更强。',
  submitLabel: '启动植被指数任务',
  runningLabel: '正在计算 NDVI / EVI',
  idleLabel: '等待植被指数任务启动',
  failedLabel: '植被指数任务失败',
} as const
</script>

<template>
  <IndexTaskWorkbench :config="config" />
</template>
