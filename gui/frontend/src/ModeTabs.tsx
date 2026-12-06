export type Mode = 'pipeline' | 'extract' | 'discover'

const LABELS: Record<Mode, string> = { pipeline: 'Pipeline', extract: 'Extract', discover: 'Discover' }

export default function ModeTabs({ mode, onMode }: { mode: Mode; onMode: (m: Mode) => void }) {
  return (
    <div className="tabs" role="tablist">
      {(Object.keys(LABELS) as Mode[]).map((m) => (
        <button key={m} role="tab" aria-selected={mode === m} className={mode === m ? 'active' : ''} onClick={() => onMode(m)}>
          {LABELS[m]}
        </button>
      ))}
    </div>
  )
}
