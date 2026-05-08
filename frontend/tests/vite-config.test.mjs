import test from 'node:test'
import assert from 'node:assert/strict'
import { loadConfigFromFile } from 'vite'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const currentDir = dirname(fileURLToPath(import.meta.url))
const configFile = resolve(currentDir, '../vite.config.ts')

const withEnv = async (overrides, load) => {
  const previous = new Map()
  for (const [key, value] of Object.entries(overrides)) {
    previous.set(key, process.env[key])
    if (value === undefined) {
      delete process.env[key]
    } else {
      process.env[key] = value
    }
  }

  try {
    return await load()
  } finally {
    for (const [key, value] of previous.entries()) {
      if (value === undefined) {
        delete process.env[key]
      } else {
        process.env[key] = value
      }
    }
  }
}

const loadServeConfig = (overrides = {}) =>
  withEnv(overrides, async () => {
    const result = await loadConfigFromFile({ command: 'serve', mode: 'test' }, configFile)
    if (!result) {
      throw new Error('Failed to load Vite config')
    }
    return result.config
  })

test('uses port 8000 as the default backend proxy target', async () => {
  const config = await loadServeConfig({ VITE_BACKEND_TARGET: undefined })

  assert.equal(config.server.proxy['/api'].target, 'http://127.0.0.1:8000')
  assert.equal(config.server.proxy['/static'].target, 'http://127.0.0.1:8000')
})

test('allows overriding the backend proxy target with VITE_BACKEND_TARGET', async () => {
  const config = await loadServeConfig({ VITE_BACKEND_TARGET: 'http://127.0.0.1:8001' })

  assert.equal(config.server.proxy['/api'].target, 'http://127.0.0.1:8001')
  assert.equal(config.server.proxy['/static'].target, 'http://127.0.0.1:8001')
})
