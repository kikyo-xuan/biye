<script setup lang="ts">
import { computed, reactive, ref } from 'vue'
import { useRouter } from 'vue-router'
import { useAuthStore } from '../stores/auth'
import sealImage from '../assets/agritwin-seal.svg'
import loginBgUser from '../assets/login-bg-user.png'

const router = useRouter()
const authStore = useAuthStore()
const mode = ref<'login' | 'register'>('login')
const loginForm = reactive({
  username: '',
  password: '',
})
const registerForm = reactive({
  display_name: '',
  username: '',
  password: '',
  confirm_password: '',
})
const errorMessage = ref('')
const actionLabel = computed(() => (mode.value === 'login' ? '用户登录' : '用户注册'))
const secondaryLabel = computed(() => (mode.value === 'login' ? '没有账号？立即注册' : '已有账号？返回登录'))
const usernameModel = computed({
  get: () => (mode.value === 'login' ? loginForm.username : registerForm.username),
  set: (value: string) => {
    if (mode.value === 'login') {
      loginForm.username = value
    } else {
      registerForm.username = value
    }
  },
})
const passwordModel = computed({
  get: () => (mode.value === 'login' ? loginForm.password : registerForm.password),
  set: (value: string) => {
    if (mode.value === 'login') {
      loginForm.password = value
    } else {
      registerForm.password = value
    }
  },
})

const loginPageStyle = {
  backgroundImage: `linear-gradient(180deg, rgba(6, 18, 32, 0.18), rgba(6, 18, 32, 0.34)), url(${loginBgUser})`,
}

const submit = async () => {
  errorMessage.value = ''
  try {
    if (mode.value === 'login') {
      await authStore.login(loginForm)
    } else {
      if (registerForm.password !== registerForm.confirm_password) {
        errorMessage.value = '两次输入的密码不一致'
        return
      }
      await authStore.register({
        display_name: registerForm.display_name,
        username: registerForm.username,
        password: registerForm.password,
      })
    }
    router.push('/dashboard')
  } catch (error: any) {
    errorMessage.value = error?.response?.data?.detail ?? (mode.value === 'login' ? '账号或密码错误' : '注册失败，请检查输入')
    console.error(error)
  }
}

const toggleMode = () => {
  errorMessage.value = ''
  mode.value = mode.value === 'login' ? 'register' : 'login'
}
</script>

<template>
  <div class="login-page" :style="loginPageStyle">
    <div class="login-mask" />

    <section class="login-card">
      <div class="login-brand">
        <div class="brand-tag">智慧农业</div>
        <div class="brand-logo-shell">
          <img :src="sealImage" alt="系统标识" class="brand-logo" />
        </div>
        <div class="brand-copy">
          <strong>遥感监测与推理平台</strong>
          <span>Crop Remote Sensing Monitoring Platform</span>
        </div>
      </div>

      <div class="login-form">
        <div class="form-head">
          <h1>{{ actionLabel }}</h1>
          <span>{{ mode === 'login' ? 'Sign In' : 'Register' }}</span>
        </div>

        <div v-if="mode === 'register'" class="field-stack">
          <label class="field-item">
            <span>显示名称</span>
            <input v-model="registerForm.display_name" type="text" placeholder="请输入姓名或昵称" @keyup.enter="submit" />
          </label>
        </div>

        <div class="field-stack">
          <label class="field-item">
            <span>账号</span>
            <input v-model="usernameModel" type="text" placeholder="请输入账号" @keyup.enter="submit" />
          </label>
          <label class="field-item">
            <span>密码</span>
            <input v-model="passwordModel" type="password" placeholder="请输入密码" @keyup.enter="submit" />
          </label>
          <label v-if="mode === 'register'" class="field-item">
            <span>确认密码</span>
            <input v-model="registerForm.confirm_password" type="password" placeholder="请再次输入密码" @keyup.enter="submit" />
          </label>
        </div>

        <p v-if="errorMessage" class="error-text">{{ errorMessage }}</p>

        <button class="submit-button" :disabled="authStore.loading" @click="submit">
          {{ authStore.loading ? (mode === 'login' ? '登录中...' : '注册中...') : (mode === 'login' ? '登录' : '注册并进入系统') }}
        </button>

        <button class="switch-button" type="button" @click="toggleMode">
          {{ secondaryLabel }}
        </button>
      </div>
    </section>
  </div>
</template>

<style scoped>
.login-page {
  position: relative;
  min-height: 100vh;
  display: grid;
  place-items: center;
  padding: 40px;
  overflow: hidden;
  background-position: center center;
  background-repeat: no-repeat;
  background-size: cover;
}

.login-mask {
  position: absolute;
  inset: 0;
  background:
    radial-gradient(circle at 14% 12%, rgba(255, 255, 255, 0.28), transparent 20%),
    linear-gradient(180deg, rgba(255, 255, 255, 0.02), rgba(1, 9, 16, 0.08) 36%, rgba(1, 9, 16, 0.22));
}

.login-card {
  position: relative;
  z-index: 1;
  width: min(980px, calc(100vw - 80px));
  min-height: 410px;
  display: grid;
  grid-template-columns: 320px minmax(0, 1fr);
  border-radius: 28px;
  overflow: hidden;
  background: rgba(255, 255, 255, 0.92);
  border: 1px solid rgba(255, 255, 255, 0.7);
  box-shadow:
    0 28px 80px rgba(12, 28, 21, 0.28),
    0 12px 30px rgba(12, 28, 21, 0.12);
  backdrop-filter: blur(10px);
}

.login-brand,
.login-form {
  position: relative;
  padding: 48px 40px;
}

.login-brand {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 22px;
  background:
    linear-gradient(180deg, rgba(243, 247, 242, 0.96), rgba(238, 244, 237, 0.92)),
    rgba(243, 247, 242, 0.95);
  border-right: 1px solid rgba(213, 221, 211, 0.8);
}

.brand-tag {
  min-height: 34px;
  padding: 0 18px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  border-radius: 999px;
  background: linear-gradient(90deg, rgba(75, 153, 116, 0.12), rgba(67, 129, 100, 0.08));
  color: #527060;
  font-size: 13px;
  font-weight: 700;
  letter-spacing: 0.12em;
}

.brand-logo-shell {
  width: 168px;
  height: 168px;
  display: grid;
  place-items: center;
  border-radius: 34px;
  background: rgba(255, 255, 255, 0.84);
  box-shadow:
    inset 0 0 0 1px rgba(86, 118, 98, 0.1),
    0 18px 34px rgba(71, 92, 60, 0.12);
}

.brand-logo {
  width: 132px;
  height: auto;
}

.brand-copy {
  display: grid;
  gap: 8px;
  text-align: center;
}

.brand-copy strong {
  color: #33493d;
  font-size: 24px;
  font-weight: 800;
  letter-spacing: 0.04em;
}

.brand-copy span {
  color: #809182;
  font-size: 14px;
}

.login-form {
  display: flex;
  flex-direction: column;
  justify-content: center;
  gap: 28px;
}

.form-head {
  display: grid;
  gap: 8px;
}

.form-head h1 {
  margin: 0;
  color: #1f262d;
  font-size: 36px;
  font-weight: 800;
  letter-spacing: 0.04em;
}

.form-head span {
  color: #8a97a3;
  font-size: 14px;
  letter-spacing: 0.1em;
  text-transform: uppercase;
}

.field-stack {
  display: grid;
  gap: 18px;
}

.field-item {
  display: grid;
  gap: 8px;
}

.field-item span {
  color: #5f6975;
  font-size: 14px;
  font-weight: 600;
}

.field-item input {
  height: 50px;
  padding: 0 16px;
  border-radius: 10px;
  border: 1px solid rgba(181, 188, 196, 0.92);
  background: rgba(255, 255, 255, 0.98);
  color: #1f262d;
  font-size: 15px;
  outline: none;
  transition:
    border-color 0.18s ease,
    box-shadow 0.18s ease,
    transform 0.18s ease;
}

.field-item input::placeholder {
  color: #adb5bd;
}

.field-item input:focus {
  border-color: #4a85f5;
  box-shadow: 0 0 0 4px rgba(74, 133, 245, 0.12);
  transform: translateY(-1px);
}

.error-text {
  margin: -6px 0 0;
  color: #d45e5e;
  font-size: 13px;
}

.submit-button {
  height: 52px;
  border: 0;
  border-radius: 10px;
  background: linear-gradient(90deg, #4a85f5, #4f9bff);
  color: #fff;
  font-size: 16px;
  font-weight: 800;
  letter-spacing: 0.16em;
  box-shadow: 0 12px 28px rgba(73, 131, 241, 0.22);
}

.switch-button {
  min-height: 44px;
  border: 1px solid rgba(181, 188, 196, 0.92);
  border-radius: 10px;
  background: rgba(255, 255, 255, 0.65);
  color: #425261;
  font-size: 14px;
  font-weight: 700;
}

.submit-button:disabled {
  cursor: wait;
  opacity: 0.82;
}

@media (max-width: 900px) {
  .login-page {
    padding: 20px;
  }

  .login-card {
    width: min(520px, calc(100vw - 40px));
    grid-template-columns: 1fr;
  }

  .login-brand {
    padding-bottom: 22px;
    border-right: 0;
    border-bottom: 1px solid rgba(213, 221, 211, 0.8);
  }

  .login-form {
    padding-top: 28px;
  }
}
</style>
