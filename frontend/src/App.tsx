import { useCallback, useEffect, useState } from 'react'
import { api, localizeError } from './api/client'
import type { Experiment } from './types/api'
import { StatusPill } from './components/StatusPill'
import { MetricChart } from './components/MetricChart'
import { MetricTable } from './components/MetricTable'
import { ExperimentForm } from './components/ExperimentForm'
import { date, percent } from './utils/format'

import { useExperimentDetail } from './hooks/useExperimentDetail'

export function App() {
  const [health, setHealth] = useState('Проверка соединения')
  const [experiments, setExperiments] = useState<Experiment[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [showForm, setShowForm] = useState(false)
  const [selectedId, setSelectedId] = useState(() => location.pathname.split('/').pop() !== 'experiments' ? location.pathname.split('/').pop() ?? '' : '')
  const refreshList = useCallback(async () => {
    try { setExperiments(await api.listExperiments()); setError('') }
    catch (reason) { setError(reason instanceof Error ? reason.message : 'Не удалось загрузить эксперименты.') }
    finally { setLoading(false) }
  }, [])
  useEffect(() => {
    api.health().then(() => setHealth('API подключён')).catch(() => setHealth('API недоступен'))
    void refreshList()
    const onPop = () => setSelectedId(location.pathname.split('/').pop() !== 'experiments' ? location.pathname.split('/').pop() ?? '' : '')
    addEventListener('popstate', onPop); return () => removeEventListener('popstate', onPop)
  }, [refreshList])

  const { detail, workers, metrics, detailError, starting, start } = useExperimentDetail(selectedId, refreshList)

  const openExperiment = (id: string) => { history.pushState({}, '', `/experiments/${id}`); setSelectedId(id); setShowForm(false) }
  const goHome = () => { history.pushState({}, '', '/'); setSelectedId(''); setShowForm(false); void refreshList() }
  const active = experiments.some(x => ['QUEUED', 'RUNNING'].includes(x.status))
  const progress = detail ? `${detail.current_round} / ${detail.config_json.rounds}` : ''

  return <main className="shell">
    <header className="topbar"><button className="brand" onClick={goHome}><span className="brand-mark">F</span><span>FedLab<small>ЛАБОРАТОРИЯ ФЕДЕРАТИВНОГО ОБУЧЕНИЯ</small></span></button><div className="connection"><i className={health === 'API подключён' ? 'online' : ''} />{health}</div></header>
    {!selectedId ? <>
      <div className="section-heading list-heading"><div><p className="eyebrow">РАБОЧАЯ ОБЛАСТЬ</p><h2>Эксперименты <span className="count">{experiments.length}</span></h2></div><button className="button primary" onClick={() => setShowForm(true)}>＋ Новый эксперимент</button></div>
      {showForm && <ExperimentForm onCancel={() => setShowForm(false)} onCreated={experiment => { setExperiments(old => [experiment, ...old]); openExperiment(experiment.id) }} />}
      {error && <div role="alert" className="error-box">{error}</div>}
      {loading ? <div className="loading-card">Загрузка экспериментов…</div> : experiments.length === 0 ? <div className="empty-card"><div className="empty-symbol">◌</div><h3>Пока нет экспериментов</h3><p>Создайте эксперимент, чтобы сравнить федеративное обучение с централизованным.</p><button className="button secondary" onClick={() => setShowForm(true)}>Создать первый эксперимент</button></div> : <div className="table-card"><div className="table-head"><span>ЭКСПЕРИМЕНТ</span><span>СОЗДАН</span><span>ПРОГРЕСС</span><span>СТАТУС</span><span /></div>{experiments.map(item => <button className="experiment-row" key={item.id} onClick={() => openExperiment(item.id)}><span className="exp-name"><b>{item.name}</b><small>{item.config_json.rounds} раундов · локальных эпох: {item.config_json.local_epochs}</small></span><span>{date(item.created_at)}</span><span>{item.current_round} / {item.config_json.rounds}</span><StatusPill status={item.status}/><span className="chevron">↗</span></button>)}</div>}
      <footer>Три независимых узла-контейнера · взвешенное усреднение FedAvg · общая отложенная тестовая выборка</footer>
    </> : <>
      <button className="back-link" onClick={goHome}>← Все эксперименты</button>
      {detailError && <div role="alert" className="error-box">{detailError}</div>}
      {!detail ? <div className="loading-card">Загрузка эксперимента…</div> : <>
        <div className="detail-title"><div><p className="eyebrow">ЭКСПЕРИМЕНТ / {detail.id.slice(0, 8)}</p><h1>{detail.name}</h1><p className="muted">Создан: {date(detail.created_at)}</p></div><div className="detail-actions"><StatusPill status={detail.status}/>{detail.status === 'CREATED' && <button className="button primary" disabled={starting || active} onClick={() => void start()}>{starting ? 'Запуск…' : 'Начать обучение'}</button>}</div></div>
        {active && detail.status === 'CREATED' && <p className="help">Дождитесь завершения активного эксперимента, прежде чем запускать следующий.</p>}
        {detail.failure_reason && <div className="error-box"><b>Эксперимент завершился с ошибкой</b><br/>{localizeError(detail.failure_reason)}</div>}
        <div className="progress-card"><div><span className="eyebrow">ХОД РАУНДОВ</span><strong>{progress}</strong><small>раунды связи</small></div><div className="progress-track"><i style={{ width: `${detail.current_round / detail.config_json.rounds * 100}%` }}/></div><div><span className="eyebrow">ПАРАМЕТРЫ</span><p>{detail.config_json.local_epochs} эпох · пакет {detail.config_json.batch_size} · зерно {detail.config_json.seed}</p></div></div>
        <div className="detail-grid"><section className="panel metric-panel"><div className="section-heading"><div><p className="eyebrow">КАЧЕСТВО МОДЕЛИ</p><h2>Метрики на тестовых данных</h2></div><span className="muted">По раундам связи</span></div><MetricChart rows={metrics?.rounds ?? []}/></section>
          <section className="panel workers-panel"><div className="section-heading"><div><p className="eyebrow">РАСПРЕДЕЛЁННЫЕ УЗЛЫ</p><h2>Разбиение данных по узлам</h2></div><span className="muted">3 контейнера</span></div>{workers.map(worker => <div className="worker-row" key={worker.worker_id}><div className="worker-glyph">{worker.worker_id.slice(-1)}</div><div className="worker-main"><b>{worker.worker_id}</b><small>{worker.sample_count} обучающих примеров · злокачественный класс: {percent(worker.class_proportions['1'])}</small></div><StatusPill status={worker.status}/></div>)}</section>
          <section className="panel"><div className="section-heading"><div><p className="eyebrow">ИТОГОВОЕ СРАВНЕНИЕ</p><h2>Федеративная и централизованная модели</h2></div></div>{metrics?.final_metrics ? <MetricTable finalMetrics={metrics.final_metrics} baseline={metrics.baseline_metrics}/> : <div className="empty-chart">Сравнение появится после завершения раундов и обучения базовой модели.</div>}</section>
          <section className="panel"><div className="section-heading"><div><p className="eyebrow">ИСТОРИЯ РАУНДОВ</p><h2>Принятые обновления</h2></div></div>{detail.rounds.length ? <div className="round-list">{detail.rounds.map(round => <div className="round-row" key={round.round_number}><div className="round-index">{String(round.round_number).padStart(2, '0')}</div><div><b>Раунд {round.round_number}</b><small>{round.accepted_worker_ids.length ? `Приняты от: ${round.accepted_worker_ids.join(', ')}` : round.error_message ? localizeError(round.error_message) : 'Ожидание обновлений от узлов'}</small></div><StatusPill status={round.status}/></div>)}</div> : <div className="empty-chart">Раунды ещё не запускались.</div>}</section>
        </div>
        <div className="export-bar"><span><b>Файлы эксперимента</b><small>Веса модели и полный отчёт в JSON</small></span><a className={`button secondary ${detail.status !== 'COMPLETED' ? 'disabled' : ''}`} href={detail.status === 'COMPLETED' ? api.exportUrl(detail.id, 'model') : undefined} aria-disabled={detail.status !== 'COMPLETED'}>↓ Модель</a><a className={`button secondary ${detail.status !== 'COMPLETED' ? 'disabled' : ''}`} href={detail.status === 'COMPLETED' ? api.exportUrl(detail.id, 'report') : undefined} aria-disabled={detail.status !== 'COMPLETED'}>↓ Отчёт</a></div>
      </>}
    </>}
  </main>
}

