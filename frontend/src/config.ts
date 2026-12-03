import bounds from '../../shared/config.json'

export const configBounds = bounds

export const defaultConfig = Object.fromEntries(
  Object.entries(configBounds).map(([key, value]) => [key, value.default]),
) as Record<keyof typeof configBounds, number>

defaultConfig.worker_timeout_seconds = Number(
  import.meta.env.VITE_WORKER_TIMEOUT_SECONDS ?? defaultConfig.worker_timeout_seconds,
)
