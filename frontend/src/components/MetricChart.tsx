import type { Metrics, MetricsResponse } from '../types/api'
import { metricLabels } from '../labels'

export function MetricChart({ rows }: { rows: MetricsResponse['rounds'] }) {
  const keys: (keyof Metrics)[] = ['accuracy', 'precision', 'recall', 'f1']
  if (!rows.length) return <div className="empty-chart">Метрики на тестовой выборке появятся после первого раунда.</div>
  const width = 660, height = 230, left = 42, right = 18, top = 18, bottom = 32
  const x = (ix: number) => left + ix * (width - left - right) / Math.max(1, rows.length - 1)
  const y = (value: number) => top + (1 - value) * (height - top - bottom)
  const colors = ['#71d6bd', '#e9bd77', '#94a9ff', '#ed8fd0']
  return <div className="chart-wrap"><svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Метрики на общей тестовой выборке по раундам связи">
    {[0, .25, .5, .75, 1].map(v => <g key={v}><line x1={left} x2={width - right} y1={y(v)} y2={y(v)} className="gridline"/><text x={left - 9} y={y(v) + 4} textAnchor="end" className="axis-label">{Math.round(v * 100)}%</text></g>)}
    {rows.map((row, ix) => <text key={row.round_number} x={x(ix)} y={height - 8} textAnchor="middle" className="axis-label">{row.round_number}</text>)}
    {keys.map((key, lineIx) => <g key={key}><polyline fill="none" stroke={colors[lineIx]} strokeWidth="2.5" points={rows.map((r, ix) => `${x(ix)},${y(r.metrics[key])}`).join(' ')} />{rows.map((r, ix) => <circle key={`${key}-${r.round_number}`} cx={x(ix)} cy={y(r.metrics[key])} r="3.5" fill={colors[lineIx]} />)}</g>)}
  </svg><div className="legend">{keys.map((key, ix) => <span key={key}><i style={{ background: colors[ix] }} />{metricLabels[key]}</span>)}</div><p className="chart-note">Метрики рассчитаны на общей отложенной тестовой выборке. По вертикали показано значение метрики.</p></div>
}

