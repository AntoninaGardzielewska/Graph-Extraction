export type Mode = 'extract' | 'discover'

export default function ModeTabs({ mode, onMode }: { mode: Mode; onMode: (m: Mode) => void }) {
  return (
    <div className="tabs" role="tablist">
      {(['extract', 'discover'] as const).map((m) => (
        <button key={m} role="tab" aria-selected={mode === m} className={mode === m ? 'active' : ''} onClick={() => onMode(m)}>
          {m === 'extract' ? 'Extract' : 'Discover'}
        </button>
      ))}
    </div>
  )
}
