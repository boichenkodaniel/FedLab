import { statusLabels } from '../labels'

export function StatusPill({ status }: { status: string }) {
  return <span className={`pill pill-${status.toLowerCase()}`}><i />{statusLabels[status] ?? status}</span>
}

