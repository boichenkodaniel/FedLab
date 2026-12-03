export type Status = 'CREATED' | 'QUEUED' | 'RUNNING' | 'COMPLETED' | 'FAILED'

export interface ExperimentConfig {
  rounds: number
  local_epochs: number
  learning_rate: number
  batch_size: number
  seed: number
  worker_timeout_seconds: number
}

export interface Experiment {
  id: string
  name: string
  status: Status
  config_json: ExperimentConfig
  created_at: string
  started_at: string | null
  finished_at: string | null
  current_round: number
  failure_reason: string | null
}

export interface Round {
  round_number: number
  status: string
  started_at: string
  finished_at: string | null
  responding_worker_ids: string[]
  accepted_worker_ids: string[]
  metrics_json: Metrics | null
  error_code: string | null
  error_message: string | null
}

export interface Metrics {
  loss: number
  accuracy: number
  precision: number
  recall: number
  f1: number
}

export interface Worker {
  worker_id: string
  status: string
  sample_count: number
  class_counts: Record<string, number>
  class_proportions: Record<string, number>
}

export interface ExperimentDetail extends Experiment {
  rounds: Round[]
}

export interface MetricsResponse {
  rounds: { round_number: number; metrics: Metrics }[]
  baseline_metrics: Metrics | null
  final_metrics: Metrics | null
}
