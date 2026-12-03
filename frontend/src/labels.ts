import type { Metrics } from './types/api'

export const statusLabels: Record<string, string> = {
  CREATED: 'Создан', QUEUED: 'В очереди', RUNNING: 'Выполняется', COMPLETED: 'Завершён', FAILED: 'Ошибка',
  IDLE: 'Ожидает', TRAINING: 'Обучается', RESPONDED: 'Ответил', TIMEOUT: 'Тайм-аут', ERROR: 'Ошибка',
}
export const metricLabels: Record<keyof Metrics, string> = {
  accuracy: 'Точность', precision: 'Точность класса', recall: 'Полнота', f1: 'F1-мера', loss: 'Потери',
}
export const configLabels: Record<string, string> = {
  rounds: 'Количество раундов', local_epochs: 'Локальных эпох', learning_rate: 'Скорость обучения',
  batch_size: 'Размер пакета', seed: 'Случайное зерно', worker_timeout_seconds: 'Тайм-аут узла (сек.)',
}

