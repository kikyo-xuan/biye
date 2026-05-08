import { createApp } from 'vue'
import { createPinia } from 'pinia'
import 'ol/ol.css'
import App from './App.vue'
import router from './router'
import { useAuthStore } from './stores/auth'
import './styles/main.css'

const app = createApp(App)
const pinia = createPinia()

app.use(pinia)
app.use(router)

const authStore = useAuthStore(pinia)
authStore.restore().catch(() => undefined)

app.mount('#app')
