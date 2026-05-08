import { createRouter, createWebHistory } from 'vue-router'
import type { UserProfile } from '../types/api'

const routes = [
  {
    path: '/login',
    name: 'login',
    component: () => import('../views/LoginView.vue'),
    meta: { title: '登录' },
  },
  {
    path: '/',
    component: () => import('../components/AppShell.vue'),
    children: [
      {
        path: '',
        redirect: '/dashboard',
      },
      {
        path: '/dashboard',
        name: 'dashboard',
        component: () => import('../views/DashboardView.vue'),
        meta: { title: '总览' },
      },
      {
        path: '/upload',
        name: 'upload',
        component: () => import('../views/UploadView.vue'),
        meta: { title: '数据接入' },
      },
      {
        path: '/image-completion',
        name: 'image-completion',
        component: () => import('../views/ImageCompletionView.vue'),
        meta: { title: '影像补全' },
      },
      {
        path: '/temporal-reconstruction',
        name: 'temporal-reconstruction',
        component: () => import('../views/TemporalReconstructionView.vue'),
        meta: { title: '时序重建' },
      },
      {
        path: '/crop-classification',
        name: 'crop-classification',
        component: () => import('../views/CropClassificationView.vue'),
        meta: { title: '作物分类' },
      },
      {
        path: '/vegetation-index',
        name: 'vegetation-index',
        component: () => import('../views/VegetationIndexView.vue'),
        meta: { title: '植被覆盖指数' },
      },
      {
        path: '/salinity-index',
        name: 'salinity-index',
        component: () => import('../views/SalinityIndexView.vue'),
        meta: { title: '盐碱地指数' },
      },
      {
        path: '/anytimeformer',
        name: 'anytimeformer',
        component: () => import('../views/AnytimeFormerView.vue'),
        meta: { title: 'AnytimeFormer' },
      },
      {
        path: '/user-center',
        name: 'user-center',
        component: () => import('../views/UserCenterView.vue'),
        meta: { title: '用户中心' },
      },
      {
        path: '/task-detail',
        name: 'task-detail',
        component: () => import('../views/TaskDetailView.vue'),
        meta: { title: '任务详情' },
      },
      {
        path: '/tasks',
        redirect: '/user-center',
      },
      {
        path: '/admin',
        name: 'admin',
        component: () => import('../views/AdminView.vue'),
        meta: { title: '系统配置', requiresAdmin: true },
      },
    ],
  },
]

const router = createRouter({
  history: createWebHistory(),
  routes,
})

router.beforeEach((to) => {
  const token = localStorage.getItem('agritwin-token')
  const rawUser = localStorage.getItem('agritwin-user')
  const user = rawUser ? (JSON.parse(rawUser) as UserProfile) : null

  if (to.path !== '/login' && !token) {
    return '/login'
  }
  if (to.path === '/login' && token) {
    return '/dashboard'
  }
  if (to.meta.requiresAdmin && user?.role !== 'admin') {
    return '/dashboard'
  }
  return true
})

export default router
