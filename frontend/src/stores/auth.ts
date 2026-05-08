import { computed, ref } from 'vue'
import { defineStore } from 'pinia'
import { fetchCurrentUser, login as loginRequest, logout as logoutRequest, register as registerRequest } from '../services/api'
import type { LoginPayload, RegisterPayload, UserProfile } from '../types/api'

export const useAuthStore = defineStore('auth', () => {
  const cachedUser = localStorage.getItem('agritwin-user')
  const token = ref(localStorage.getItem('agritwin-token') ?? '')
  const user = ref<UserProfile | null>(cachedUser ? (JSON.parse(cachedUser) as UserProfile) : null)
  const loading = ref(false)

  const isAuthenticated = computed(() => Boolean(token.value))
  const isAdmin = computed(() => user.value?.role === 'admin')
  const roleLabel = computed(() => (user.value?.role === 'admin' ? '系统管理员' : '业务用户'))
  const avatarLabel = computed(() => {
    const source = user.value?.display_name?.trim() || user.value?.username?.trim() || 'AT'
    return source.slice(0, 2).toUpperCase()
  })

  const persistAuth = (nextToken: string, nextUser: UserProfile) => {
    token.value = nextToken
    user.value = nextUser
    localStorage.setItem('agritwin-token', nextToken)
    localStorage.setItem('agritwin-user', JSON.stringify(nextUser))
  }

  const clearAuth = () => {
    token.value = ''
    user.value = null
    localStorage.removeItem('agritwin-token')
    localStorage.removeItem('agritwin-user')
  }

  const login = async (payload: LoginPayload) => {
    loading.value = true
    try {
      const response = await loginRequest(payload)
      persistAuth(response.token, response.user)
    } finally {
      loading.value = false
    }
  }

  const register = async (payload: RegisterPayload) => {
    loading.value = true
    try {
      const response = await registerRequest(payload)
      persistAuth(response.token, response.user)
    } finally {
      loading.value = false
    }
  }

  const restore = async () => {
    if (!token.value) return
    try {
      user.value = await fetchCurrentUser()
      localStorage.setItem('agritwin-user', JSON.stringify(user.value))
    } catch (error) {
      clearAuth()
      throw error
    }
  }

  const logout = async () => {
    try {
      if (token.value) {
        await logoutRequest()
      }
    } finally {
      clearAuth()
    }
  }

  return {
    token,
    user,
    loading,
    isAuthenticated,
    isAdmin,
    roleLabel,
    avatarLabel,
    login,
    register,
    restore,
    logout,
  }
})
