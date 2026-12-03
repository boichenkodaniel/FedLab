import { useState, type FormEvent } from 'react'
import { api } from '../api/client'
import { configBounds, defaultConfig } from '../config'
import { configLabels } from '../labels'
import type { Experiment, ExperimentConfig } from '../types/api'

export function ExperimentForm({ onCreated, onCancel }: { onCreated: (experiment: Experiment) => void; onCancel: () => void }) {
  const [name, setName] = useState('')
  const [values, setValues] = useState<ExperimentConfig>({ ...defaultConfig })
  const [error, setError] = useState('')
  const [saving, setSaving] = useState(false)
  async function submit(event: FormEvent) {
    event.preventDefault(); setError('')
    if (!name.trim()) { setError('Введите название эксперимента.'); return }
    setSaving(true)
    try { onCreated(await api.createExperiment(name.trim(), values)) }
    catch (reason) { setError(reason instanceof Error ? reason.message : 'Не удалось создать эксперимент.') }
    finally { setSaving(false) }
  }
  return <form className="form-card" onSubmit={submit}>
    <div className="section-heading"><div><p className="eyebrow">НОВЫЙ ЗАПУСК</p><h2>Параметры эксперимента</h2></div><button className="icon-button" type="button" onClick={onCancel} aria-label="Закрыть">×</button></div>
    <label className="field full">Название эксперимента<input maxLength={120} value={name} onChange={e => setName(e.target.value)} placeholder="Например, перекос классов" required /></label>
    <div className="field-grid">{Object.entries(configBounds).map(([key, bound]) => <label className="field" key={key}>{configLabels[key] ?? key}<input type="number" min={bound.min} max={bound.max} step={bound.step} value={values[key as keyof ExperimentConfig]} onChange={e => setValues(old => ({ ...old, [key]: Number(e.target.value) }))} required />{key === 'learning_rate' && <small className="field-hint">Шаг значения: 0,0001. Значение по умолчанию 0,05 допустимо.</small>}</label>)}</div>
    <div className="readonly"><span>Набор данных <b>WDBC (Wisconsin)</b></span><span>Модель <b>Двоичный классификатор MLP</b></span><span>Узлы <b>3 · перекос классов</b></span></div>
    <p className="help">Одновременно выполняется только один эксперимент. Создание эксперимента не запускает обучение.</p>
    {error && <p role="alert" className="error-box">{error}</p>}
    <div className="actions"><button type="button" className="button secondary" onClick={onCancel}>Отмена</button><button className="button primary" disabled={saving}>{saving ? 'Создание…' : 'Создать эксперимент'}</button></div>
  </form>
}

