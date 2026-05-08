<script setup lang="ts">
import IndexTaskWorkbench from '../components/IndexTaskWorkbench.vue'

const config = {
  modelFamily: 'SalinityIndex',
  taskType: '盐碱地指数',
  title: '盐碱地指数',
  subtitle: '计算 NDSI / CRSI 时序曲线，支持单时间点图像查看、矩阵下载和像元悬停 / 点击查询。',
  formulas: ['NDSI = (Red - NIR) / (Red + NIR)', 'CRSI = ((Red * Red) - (Green * Blue)) / ((Red * Red) + (Green * Blue))'],
  colorGuide: '可视化颜色遵循“低值蓝 / 绿，高值亮红 / 白”的语义，高值表示盐分或胁迫更重。',
  valueSemantics: '盐碱指数属于负向指标，数值越高通常表示盐渍化和胁迫越明显。',
  submitLabel: '启动盐碱指数任务',
  runningLabel: '正在计算 NDSI / CRSI',
  idleLabel: '等待盐碱指数任务启动',
  failedLabel: '盐碱指数任务失败',
} as const
</script>

<template>
  <IndexTaskWorkbench :config="config" />
</template>
