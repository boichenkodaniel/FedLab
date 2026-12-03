export const date = (value: string | null) => value ? new Date(value).toLocaleString('ru-RU') : '—'
export const percent = (value?: number) => value == null ? '—' : `${(value * 100).toLocaleString('ru-RU', { maximumFractionDigits: 1 })}%`
