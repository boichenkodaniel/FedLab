import type { Experiment, ExperimentConfig, ExperimentDetail, MetricsResponse, Worker } from '../types/api'

const base = import.meta.env.VITE_API_BASE_URL ?? 'http://localhost:8000/api'
const errorMessages: Record<string, string> = {
  'Experiment name cannot be blank': 'Название эксперимента не может быть пустым.',
  'Experiment not found': 'Эксперимент не найден.',
  'Only a newly created experiment can be started': 'Запустить можно только новый эксперимент.',
  'Another experiment is already active': 'Другой эксперимент уже выполняется.',
  'Artifact is not available yet': 'Файл эксперимента пока недоступен.',
  'Artifact is not available': 'Файл эксперимента недоступен.',
  'Fewer than two valid workers responded before timeout.': 'До истечения времени ответили менее двух узлов.',
  'Backend restarted while the experiment was in progress. Start a new experiment to retry.': 'Backend перезапустился во время эксперимента. Создайте новый эксперимент и повторите запуск.',
  'The experiment failed during worker training, evaluation, persistence, or export.': 'Ошибка во время обучения узлов, оценки модели, сохранения данных или подготовки файлов.',
}

export function localizeError(message: string): string {
  return errorMessages[message] ?? message
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${base}${path}`, {
    ...init,
    headers: { 'Content-Type': 'application/json', ...init?.headers },
  })
  if (!response.ok) {
    const body = await response.json().catch(() => ({}))
    const detail = typeof body.detail === 'string' ? body.detail : ''
    throw new Error(localizeError(detail) || `Запрос завершился с ошибкой (${response.status}).`)
  }
  return response.json() as Promise<T>
}

export const api = {
  health: () => request<{ status: string }>('/health'),
  listExperiments: () => request<Experiment[]>('/experiments'),
  createExperiment: (name: string, config: ExperimentConfig) =>
    request<Experiment>('/experiments', { method: 'POST', body: JSON.stringify({ name, config }) }),
  getExperiment: (id: string, signal?: AbortSignal) => request<ExperimentDetail>(`/experiments/${id}`, { signal }),
  startExperiment: (id: string) => request<Experiment>(`/experiments/${id}/start`, { method: 'POST' }),
  getWorkers: (id: string, signal?: AbortSignal) => request<Worker[]>(`/experiments/${id}/nodes`, { signal }),
  getMetrics: (id: string, signal?: AbortSignal) => request<MetricsResponse>(`/experiments/${id}/metrics`, { signal }),
  exportUrl: (id: string, type: 'model' | 'report') => `${base}/experiments/${id}/export/${type}`,
}
