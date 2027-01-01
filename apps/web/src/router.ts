import { createRouter, createWebHistory, type RouteRecordRaw } from 'vue-router'

/** 七个页面：默认进检测页。每页顶部都写清自己做什么，单独打开也看得懂。 */
const routes: RouteRecordRaw[] = [
  { path: '/', redirect: '/detect' },
  {
    path: '/detect',
    name: 'detect',
    component: () => import('./pages/DetectPage.vue'),
    meta: { title: '检测' },
  },
  {
    path: '/batch',
    name: 'batch',
    component: () => import('./pages/BatchPage.vue'),
    meta: { title: '批量' },
  },
  {
    path: '/history',
    name: 'history',
    component: () => import('./pages/HistoryPage.vue'),
    meta: { title: '历史' },
  },
  {
    path: '/stats',
    name: 'stats',
    component: () => import('./pages/StatsPage.vue'),
    meta: { title: '统计' },
  },
  {
    path: '/trace',
    name: 'trace',
    component: () => import('./pages/TracePage.vue'),
    meta: { title: '追溯' },
  },
  {
    path: '/models',
    name: 'models',
    component: () => import('./pages/ModelPage.vue'),
    meta: { title: '模型' },
  },
  {
    path: '/reviews',
    name: 'reviews',
    component: () => import('./pages/ReviewPage.vue'),
    meta: { title: '复核' },
  },
  { path: '/:pathMatch(.*)*', redirect: '/detect' },
]

const router = createRouter({
  history: createWebHistory(import.meta.env.BASE_URL),
  routes,
  scrollBehavior: () => ({ top: 0 }),
})

router.afterEach((to) => {
  const title = (to.meta.title as string) || ''
  document.title = title ? `${title} · 焊缝缺陷检测与区段分析` : '焊缝缺陷检测与区段分析'
})

export default router
