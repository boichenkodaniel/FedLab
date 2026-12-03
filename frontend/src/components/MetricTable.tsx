import type { Metrics } from '../types/api'
import { metricLabels } from '../labels'
import { percent } from '../utils/format'

export function MetricTable({ finalMetrics, baseline }: { finalMetrics: Metrics; baseline: Metrics | null }) {
  const keys: (keyof Metrics)[] = ['accuracy', 'precision', 'recall', 'f1', 'loss']
  return <div className="metric-table"><div className="metric-table-head"><span>МЕТРИКА</span><span>ФЕДЕРАТИВНАЯ</span><span>БАЗОВАЯ</span></div>{keys.map(key => <div className="metric-row" key={key}><b>{metricLabels[key]}</b><span>{key === 'loss' ? finalMetrics[key].toLocaleString('ru-RU', { minimumFractionDigits: 4, maximumFractionDigits: 4 }) : percent(finalMetrics[key])}</span><span>{baseline ? key === 'loss' ? baseline[key].toLocaleString('ru-RU', { minimumFractionDigits: 4, maximumFractionDigits: 4 }) : percent(baseline[key]) : '—'}</span></div>)}</div>
}

