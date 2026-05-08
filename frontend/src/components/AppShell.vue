<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { useAuthStore } from '../stores/auth'

const route = useRoute()
const router = useRouter()
const authStore = useAuthStore()
const menuOpen = ref(false)
const profileOpen = ref(false)
const profileWrap = ref<HTMLElement | null>(null)
const now = ref(new Date())
let clockTimer: number | undefined

const allNavItems = [
  { label: '总览', path: '/dashboard', glyph: '总' },
  { label: '数据接入', path: '/upload', glyph: '数' },
  { label: '影像补全', path: '/image-completion', glyph: '补' },
  { label: '时序重建', path: '/temporal-reconstruction', glyph: '时' },
  { label: '作物分类', path: '/crop-classification', glyph: '作' },
  { label: '植被指数', path: '/vegetation-index', glyph: '植' },
  { label: '盐碱指数', path: '/salinity-index', glyph: '盐' },
  { label: '用户中心', path: '/user-center', glyph: '用' },
  { label: '系统配置', path: '/admin', glyph: '配', adminOnly: true },
]

const navItems = computed(() => allNavItems.filter((item) => !item.adminOnly || authStore.isAdmin))
const greeting = computed(() => authStore.user?.display_name ?? authStore.user?.username ?? '用户')
const timeLabel = computed(() =>
  now.value.toLocaleTimeString('zh-CN', {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  }),
)
const dateLabel = computed(() =>
  now.value.toLocaleDateString('zh-CN', {
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
  }),
)

const logout = async () => {
  await authStore.logout()
  router.push('/login')
}

const closeMenus = () => {
  menuOpen.value = false
  profileOpen.value = false
}

const handleDocumentClick = (event: MouseEvent) => {
  if (!profileWrap.value) return
  if (!profileWrap.value.contains(event.target as Node)) {
    profileOpen.value = false
  }
}

onMounted(() => {
  clockTimer = window.setInterval(() => {
    now.value = new Date()
  }, 1000)
  document.addEventListener('click', handleDocumentClick)
})

onBeforeUnmount(() => {
  if (clockTimer) {
    window.clearInterval(clockTimer)
  }
  document.removeEventListener('click', handleDocumentClick)
})
</script>

<template>
  <div class="screen-shell">
    <aside class="command-bay" :class="{ open: menuOpen }">
      <div class="bay-head">
        <div class="brand-mark">智</div>
        <div class="brand-copy">
          <strong>智慧农业遥感监测系统</strong>
          <span>Remote Sensing Monitoring</span>
        </div>
      </div>

      <div class="bay-clock">
        <small>系统时间</small>
        <strong>{{ timeLabel }}</strong>
        <span>{{ dateLabel }}</span>
      </div>

      <section class="bay-section">
        <div class="section-caption">功能导航</div>
        <nav class="nav-grid">
          <RouterLink
            v-for="item in navItems"
            :key="item.path"
            :to="item.path"
            class="nav-item"
            :class="{ active: route.path === item.path }"
            @click="closeMenus"
          >
            <span class="nav-glyph">{{ item.glyph }}</span>
            <div class="nav-copy">
              <strong>{{ item.label }}</strong>
            </div>
          </RouterLink>
        </nav>
      </section>
    </aside>

    <div class="screen-main">
      <header class="screen-topbar">
        <button class="menu-toggle" @click.stop="menuOpen = !menuOpen">导航</button>

        <div class="topbar-right">
          <div ref="profileWrap" class="profile-wrap">
            <button class="profile-button" aria-label="账户菜单" @click.stop="profileOpen = !profileOpen">
              <span class="avatar">{{ authStore.avatarLabel }}</span>
            </button>

            <div v-if="profileOpen" class="profile-menu">
              <div class="profile-menu-head">
                <strong>{{ greeting }}</strong>
                <span>{{ authStore.roleLabel }}</span>
              </div>
              <button class="profile-menu-item" @click="logout">退出登录</button>
            </div>
          </div>
        </div>
      </header>

      <main class="screen-content">
        <router-view />
      </main>
    </div>
  </div>
</template>

<style scoped>
.screen-shell {
  position: relative;
  min-height: 100vh;
  display: grid;
  grid-template-columns: 280px minmax(0, 1fr);
  gap: 18px;
  padding: 18px;
}

.screen-shell::before,
.screen-shell::after {
  content: '';
  position: fixed;
  inset: 0;
  pointer-events: none;
}

.screen-shell::before {
  background:
    radial-gradient(circle at 18% 10%, rgba(47, 133, 255, 0.16), transparent 22%),
    radial-gradient(circle at 84% 22%, rgba(49, 209, 255, 0.12), transparent 18%),
    radial-gradient(circle at 50% 100%, rgba(49, 153, 255, 0.12), transparent 32%);
}

.screen-shell::after {
  background:
    linear-gradient(rgba(111, 186, 255, 0.03) 1px, transparent 1px),
    linear-gradient(90deg, rgba(111, 186, 255, 0.03) 1px, transparent 1px);
  background-size: 80px 80px;
  opacity: 0.35;
}

.command-bay,
.screen-main {
  position: relative;
  z-index: 1;
}

.command-bay {
  position: sticky;
  top: 18px;
  height: calc(100vh - 36px);
  padding: 22px 18px;
  display: flex;
  flex-direction: column;
  gap: 18px;
  border-radius: 26px;
  border: 1px solid rgba(90, 160, 255, 0.16);
  background:
    linear-gradient(180deg, rgba(5, 16, 30, 0.95), rgba(8, 22, 38, 0.9)),
    rgba(6, 18, 32, 0.92);
  box-shadow:
    inset 0 0 0 1px rgba(54, 211, 255, 0.04),
    0 18px 42px rgba(0, 0, 0, 0.24);
  backdrop-filter: blur(18px);
}

.bay-head {
  display: grid;
  grid-template-columns: 56px minmax(0, 1fr);
  gap: 14px;
  align-items: center;
}

.brand-mark {
  width: 56px;
  height: 56px;
  display: grid;
  place-items: center;
  border-radius: 18px;
  background:
    linear-gradient(135deg, rgba(38, 122, 255, 0.36), rgba(0, 217, 255, 0.18)),
    rgba(15, 42, 68, 0.92);
  border: 1px solid rgba(106, 190, 255, 0.24);
  color: #eff8ff;
  font-size: 24px;
  font-weight: 800;
}

.brand-copy strong,
.brand-copy span {
  display: block;
}

.brand-copy strong {
  font-size: 18px;
  font-weight: 800;
  letter-spacing: 0.04em;
}

.brand-copy span {
  margin-top: 4px;
  color: rgba(209, 227, 244, 0.7);
  font-size: 13px;
  line-height: 1.5;
}

.bay-clock {
  padding: 16px 18px;
  border-radius: 20px;
  border: 1px solid rgba(90, 160, 255, 0.14);
  background:
    linear-gradient(180deg, rgba(9, 28, 51, 0.92), rgba(6, 18, 32, 0.86)),
    rgba(9, 28, 51, 0.92);
  box-shadow: inset 0 0 24px rgba(45, 132, 255, 0.08);
}

.bay-clock small,
.bay-clock span {
  display: block;
}

.bay-clock small {
  color: rgba(209, 227, 244, 0.62);
  letter-spacing: 0.08em;
}

.bay-clock strong {
  display: block;
  margin-top: 10px;
  font-family: 'Orbitron', 'Noto Sans SC', sans-serif;
  font-size: 32px;
  letter-spacing: 0.08em;
}

.bay-clock span {
  margin-top: 8px;
  color: rgba(209, 227, 244, 0.72);
}

.bay-section {
  display: grid;
  gap: 14px;
}

.section-caption {
  color: rgba(137, 210, 255, 0.84);
  font-size: 12px;
  font-weight: 700;
  letter-spacing: 0.16em;
}

.nav-grid {
  display: grid;
  gap: 12px;
}

.nav-item {
  display: grid;
  grid-template-columns: 44px minmax(0, 1fr);
  gap: 12px;
  align-items: center;
  min-height: 66px;
  padding: 0 14px;
  border-radius: 18px;
  border: 1px solid rgba(90, 160, 255, 0.08);
  background:
    linear-gradient(90deg, rgba(10, 24, 44, 0.96), rgba(7, 18, 32, 0.86)),
    rgba(7, 18, 32, 0.88);
  color: rgba(234, 244, 252, 0.84);
  transition:
    transform 0.18s ease,
    border-color 0.18s ease,
    box-shadow 0.18s ease,
    background 0.18s ease;
}

.nav-item:hover,
.nav-item.active {
  transform: translateX(4px);
  border-color: rgba(82, 185, 255, 0.34);
  background:
    linear-gradient(90deg, rgba(26, 75, 178, 0.42), rgba(8, 76, 106, 0.3)),
    rgba(10, 24, 44, 0.96);
  box-shadow:
    inset 0 0 28px rgba(31, 120, 255, 0.1),
    0 10px 24px rgba(0, 0, 0, 0.18);
  color: #fff;
}

.nav-glyph {
  width: 44px;
  height: 44px;
  display: grid;
  place-items: center;
  border-radius: 14px;
  background: rgba(255, 255, 255, 0.05);
  border: 1px solid rgba(90, 160, 255, 0.14);
  color: #75e0ff;
  font-size: 17px;
  font-weight: 800;
}

.nav-copy strong {
  font-size: 15px;
  letter-spacing: 0.04em;
}

.screen-main {
  min-width: 0;
  display: flex;
  flex-direction: column;
  gap: 18px;
}

.screen-topbar {
  position: relative;
  z-index: 30;
  overflow: visible;
  min-height: 72px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 14px;
  padding: 0 18px;
  border-radius: 22px;
  border: 1px solid rgba(95, 167, 255, 0.14);
  background:
    linear-gradient(180deg, rgba(10, 27, 47, 0.96), rgba(7, 20, 36, 0.9)),
    rgba(8, 22, 40, 0.9);
  box-shadow: var(--shadow);
}

.menu-toggle,
.profile-button {
  min-height: 44px;
  min-width: 44px;
  padding: 0 14px;
  border-radius: 12px;
  border: 1px solid rgba(95, 167, 255, 0.16);
  background: rgba(255, 255, 255, 0.04);
  color: var(--text-main);
}

.topbar-right {
  margin-left: auto;
  position: relative;
  z-index: 34;
}

.profile-wrap {
  position: relative;
  z-index: 35;
}

.avatar {
  width: 36px;
  height: 36px;
  display: inline-grid;
  place-items: center;
  border-radius: 50%;
  background: linear-gradient(135deg, rgba(68, 160, 255, 0.9), rgba(52, 217, 255, 0.68));
  color: #08131f;
  font-size: 13px;
  font-weight: 800;
  letter-spacing: 0.06em;
}

.profile-menu {
  position: absolute;
  top: calc(100% + 10px);
  right: 0;
  z-index: 40;
  width: 188px;
  padding: 12px;
  border-radius: 16px;
  border: 1px solid rgba(95, 167, 255, 0.16);
  background:
    linear-gradient(180deg, rgba(10, 27, 47, 0.98), rgba(7, 20, 36, 0.94)),
    rgba(8, 22, 40, 0.96);
  box-shadow: 0 16px 36px rgba(0, 0, 0, 0.28);
}

.profile-menu-head strong,
.profile-menu-head span {
  display: block;
}

.profile-menu-head span {
  margin-top: 4px;
  color: var(--text-soft);
  font-size: 12px;
}

.profile-menu-item {
  width: 100%;
  min-height: 42px;
  margin-top: 12px;
  border-radius: 12px;
  border: 1px solid rgba(95, 167, 255, 0.16);
  background: rgba(255, 255, 255, 0.04);
  color: var(--text-main);
}

.screen-content {
  position: relative;
  z-index: 1;
  min-width: 0;
}

@media (max-width: 1100px) {
  .screen-shell {
    grid-template-columns: 1fr;
  }

  .command-bay {
    position: fixed;
    top: 18px;
    left: 18px;
    width: min(320px, calc(100vw - 36px));
    transform: translateX(calc(-100% - 24px));
    transition: transform 0.22s ease;
  }

  .command-bay.open {
    transform: translateX(0);
  }
}
</style>
