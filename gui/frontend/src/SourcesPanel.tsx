import type { Source, StudyProfile } from './api'

const LABELS: [Exclude<keyof StudyProfile, 'extras' | 'design'> & string, string][] = [
  ['sample_size', 'n'],
  ['control_size', 'controls'],
  ['species', 'species'],
  ['population', 'population'],
  ['randomized', 'randomised'],
  ['blinding', 'blinding'],
  ['controlled', 'control group'],
  ['duration', 'duration'],
  ['year', 'year'],
  ['cell_line', 'cell line'],
  ['replicates', 'replicates'],
  ['dose', 'dose'],
]

const show = (v: unknown) => (v === true ? 'yes' : v === false ? 'no' : String(v))

/** Each source's study parameters and score. They describe the source, not the graph. */
export default function SourcesPanel({ sources, colorOf }: { sources: Source[]; colorOf?: (name: string) => string }) {
  if (!sources.length) return null
  return (
    <section className="sources-panel">
      <h3>Sources</h3>
      {sources.map((s) => {
        const p = s.profile
        return (
          <details key={s.name} className="source-card">
            <summary>
              {colorOf && <i className="dot" style={{ background: colorOf(s.name) }} />}
              <b>{s.name}</b>
              <span className="design">{p ? p.design.replace(/_/g, ' ') : 'not profiled'}</span>
              {p?.sample_size != null && <span className="param">n={p.sample_size}</span>}
              <span className="score" title={s.breakdown.join(' × ')}>score {s.score.toFixed(s.score < 10 ? 2 : 1)}</span>
            </summary>
            {p ? (
              <dl>
                {LABELS.filter(([k]) => p[k] != null).map(([k, label]) => (
                  <div key={k} title={p[`${k}_quote`] ? `“${p[`${k}_quote`]}”` : undefined}>
                    <dt>{label}</dt>
                    <dd>{show(p[k])}</dd>
                  </div>
                ))}
                {p.extras.map((x) => (
                  <div key={x.name} title={`“${x.quote}”`}>
                    <dt>{x.name}</dt>
                    <dd>{x.value}</dd>
                  </div>
                ))}
              </dl>
            ) : (
              <p className="muted">No study parameters: the source profiler is off or couldn't read this source.</p>
            )}
            <p className="breakdown">{s.breakdown.join(' × ')}</p>
            {s.rejected.length > 0 && (
              <p className="rejected">
                Not in the text, so ignored:{' '}
                {s.rejected.map((r) => `${r.field} = ${show(r.value)} (${r.reason})`).join('; ')}
              </p>
            )}
          </details>
        )
      })}
      <p className="muted hint-small">Hover a value to see the words it was taken from.</p>
    </section>
  )
}
