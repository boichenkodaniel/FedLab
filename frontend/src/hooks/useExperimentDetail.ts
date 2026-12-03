import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from '../api/client'

async function fetchDetail(id: string, signal?: AbortSignal) {
  const [detail, workers, metrics] = await Promise.all([
    api.getExperiment(id, signal), api.getWorkers(id, signal), api.getMetrics(id, signal),
  ])
  return { detail, workers, metrics }
}

/** Own detail loading, polling and launch state; presentation stays in App. */
export function useExperimentDetail(id: string, onStarted: () => Promise<void>) {
  const [data, setData] = useState<Awaited<ReturnType<typeof fetchDetail>> | null>(null)
  const [error, setError] = useState('')
  const [starting, setStarting] = useState(false)
  const generation = useRef(0)
  const [revision, setRevision] = useState(0)

  useEffect(() => {
    const current = ++generation.current
    const controller = new AbortController()
    let timer = 0
    setData(null)
    setError('')
    setStarting(false)
    if (!id) return
    const poll = async () => {
      try {
        const next = await fetchDetail(id, controller.signal)
        if (controller.signal.aborted || generation.current !== current) return
        setData(next)
        setError('')
        if (!['COMPLETED', 'FAILED'].includes(next.detail.status)) {
          timer = window.setTimeout(poll, 2500)
        }
      } catch (reason) {
        if (controller.signal.aborted || generation.current !== current) return
        setError(reason instanceof Error ? reason.message : 'Не удалось загрузить эксперимент.')
        timer = window.setTimeout(poll, 5000)
      }
    }
    void poll()
    return () => { controller.abort(); clearTimeout(timer); generation.current++ }
  }, [id, revision])

  const start = useCallback(async () => {
    if (!id) return
    const current = generation.current
    setStarting(true)
    try {
      await api.startExperiment(id)
      if (generation.current !== current) return
      await onStarted()
      if (generation.current === current) setRevision(value => value + 1)
    } catch (reason) {
      if (generation.current === current) setError(reason instanceof Error ? reason.message : 'Не удалось запустить эксперимент.')
    } finally {
      if (generation.current === current) setStarting(false)
    }
  }, [id, onStarted])

  const visible = data?.detail.id === id ? data : null
  return { detail: visible?.detail ?? null,
           workers: visible?.workers ?? [],
           metrics: visible?.metrics ?? null,
           detailError: error, starting, start }
}
