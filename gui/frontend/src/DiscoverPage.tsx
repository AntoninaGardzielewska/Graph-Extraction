import { useMemo, useRef, useState } from 'react'
import { discover, type Catalog, type CheckResult, type DiscoverResponse, type DiscoveredPath, type PipelineConfig } from './api'
import GraphView from './GraphView'
import InsightsPanel, { type InsightPick } from './InsightsPanel'
import { EXAMPLES, type Example } from './examples'
import ModeTabs, { type Mode } from './ModeTabs'
import PipelineSummary from './PipelineSummary'
import SourcesPanel from './SourcesPanel'
import { assignCurvature, clusterColor, edgeKey, endId, fromJSON, linkKey, linkLabel, qualifierMark, sourceColor, typeColor, type Graph, type Link, type Node } from './graph'

type Source = { name: string; text: string }

const EMPTY: Graph = { nodes: [], links: [] }

// Paths that aren't chains link their ends without one acting on the other.
const SHAPE_LABEL = { chain: 'chain', shared_target: 'shared target', common_cause: 'common cause', mixed: 'mixed directions' }
const SHAPE_HELP: Record<DiscoveredPath['shape'], (n: DiscoveredPath['nodes']) => string> = {
  chain: () => '',
  shared_target: (n) => `${n[0].name} and ${n[n.length - 1].name} both act on ${n[1].name}`,
  common_cause: (n) => `${n[1].name} acts on both ${n[0].name} and ${n[n.length - 1].name}`,
  mixed: () => 'The path changes direction more than once',
}
const hopKey = (h: DiscoveredPath['hops'][number]) =>
  `${h.subject}|${h.predicate}|${h.object}|${h.subject_qualifier ?? ''}|${h.object_qualifier ?? ''}`

type Props = {
  pipeline: PipelineConfig | null
  catalog: Catalog | null
  check: CheckResult | null
  ready: boolean
  backendError: string | null
  onMode: (m: Mode) => void
}

export default function DiscoverPage({ pipeline, catalog, check, ready, backendError, onMode }: Props) {
  const [sources, setSources] = useState<Source[]>(() => structuredClone(EXAMPLES[0].sources))
  const [maxHops, setMaxHops] = useState(EXAMPLES[0].maxHops)
  // The example the sources came from, until they are edited.
  const [example, setExample] = useState<Example | null>(EXAMPLES[0])
  const [examplesOpen, setExamplesOpen] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [result, setResult] = useState<DiscoverResponse | null>(null)
  const [graph, setGraph] = useState<Graph>(EMPTY)
  const [picked, setPicked] = useState<number | null>(null)
  const [view, setView] = useState<'paths' | 'insights'>('paths')
  const [insightPick, setInsightPick] = useState<InsightPick | null>(null)
  const [byCluster, setByCluster] = useState(false)
  const [selected, setSelected] = useState<string | null>(null)
  const [fitSignal, setFitSignal] = useState(0)
  const abortRef = useRef<AbortController | null>(null)

  const named = sources.map((s) => ({ name: s.name.trim(), text: s.text }))
  const names = named.map((s) => s.name)
  const problem =
    named.filter((s) => s.text.trim()).length < 2
      ? 'Add at least two sources with text.'
      : names.some((n) => !n)
        ? 'Every source needs a name.'
        : new Set(names).size !== names.length
          ? 'Source names must be unique.'
          : null

  async function run() {
    if (problem || !pipeline || !ready || loading) return
    abortRef.current = new AbortController()
    setLoading(true)
    setError(null)
    try {
      const res = await discover(named.filter((s) => s.text.trim()), pipeline, { maxHops }, abortRef.current.signal)
      setResult(res)
      setGraph(assignCurvature(fromJSON(res.graph)))
      setPicked(res.paths.length ? 0 : null)
      setInsightPick(null)
      setSelected(null)
      setTimeout(() => setFitSignal((n) => n + 1), 1200)
    } catch (e) {
      if ((e as Error).name !== 'AbortError') setError((e as Error).message)
    } finally {
      setLoading(false)
    }
  }

  const path = picked !== null ? result?.paths[picked] : undefined
  const highlight = useMemo(() => {
    if (insightPick) {
      const nodes = new Set(insightPick.nodes)
      const links = new Set(insightPick.links.map(edgeKey))
      // An area lights up with the relations inside it.
      if (insightPick.areas)
        for (const l of graph.links) if (nodes.has(endId(l.source)) && nodes.has(endId(l.target))) links.add(linkKey(l))
      return { nodes, links }
    }
    return path ? { nodes: new Set(path.nodes.map((n) => n.name)), links: new Set(path.hops.map(hopKey)) } : null
  }, [path, insightPick, graph])
  const clusterOf = useMemo(() => {
    const m = new Map<string, number>()
    result?.insights?.clusters.forEach((c, i) => c.nodes.forEach((n) => m.set(n, i)))
    return m
  }, [result])
  const nodeColor = byCluster
    ? (n: Node) => (clusterOf.has(n.id) ? clusterColor(clusterOf.get(n.id)!) : '#cbd5e1')
    : undefined
  const order = result?.sources ?? []
  // Edges from one source take its colour; edges several sources share are dark.
  const linkColor = (l: Link) =>
    l.sources && l.sources.length === 1 ? sourceColor(order, l.sources[0]) : '#334155'

  const update = (i: number, patch: Partial<Source>) => {
    setExample(null)
    setSources((all) => all.map((s, j) => (j === i ? { ...s, ...patch } : s)))
  }

  function loadExample(ex: Example) {
    setSources(structuredClone(ex.sources))
    setMaxHops(ex.maxHops)
    setExample(ex)
    setExamplesOpen(false)
    setResult(null)
    setGraph(EMPTY)
    setPicked(null)
    setInsightPick(null)
    setSelected(null)
  }

  return (
    <div className="app">
      <aside className="panel">
        <header>
          <h1>Graph Extraction</h1>
          <ModeTabs mode="discover" onMode={onMode} />
        </header>
        <p className="muted intro">
          Extract a graph from each source, merge them, and list the paths that <b>no single source</b> states,
          for example a → b from one source and b → c from another.
        </p>

        {backendError && <div className="error">Backend unreachable: {backendError}</div>}

        <details className="examples" open={examplesOpen} onToggle={(e) => setExamplesOpen(e.currentTarget.open)}>
          <summary>
            <b>Examples</b> <span className="muted">· {EXAMPLES.length} ready-made source sets to try</span>
          </summary>
          <div className="example-list">
            {EXAMPLES.map((ex) => (
              <button key={ex.id} className={`example ${example?.id === ex.id ? 'active' : ''}`} onClick={() => loadExample(ex)}>
                <span className="example-title">{ex.title}</span>
                <span className="example-tags">
                  {ex.tags.map((t) => <span key={t} className="badge">{t}</span>)}
                  <span className="muted">{ex.sources.length} sources · {ex.maxHops} hops</span>
                </span>
                <span className="example-desc">{ex.description}</span>
              </button>
            ))}
          </div>
        </details>
        {example && !examplesOpen && (
          <div className="example-note">
            <b>{example.title}.</b> {example.description}
          </div>
        )}

        {sources.map((s, i) => (
          <div key={i} className="source">
            <div className="row">
              <i className="dot" style={{ background: sourceColor(names, s.name.trim()) }} />
              <input
                className="search grow"
                value={s.name}
                onChange={(e) => update(i, { name: e.target.value })}
                placeholder="Source name"
                aria-label={`Name of source ${i + 1}`}
              />
              {sources.length > 2 && (
                <button className="danger" onClick={() => {
                    setExample(null)
                    setSources((all) => all.filter((_, j) => j !== i))
                  }} aria-label={`Remove source ${i + 1}`}>
                  ✕
                </button>
              )}
            </div>
            <textarea
              value={s.text}
              onChange={(e) => update(i, { text: e.target.value })}
              placeholder="Paste the text of this article or document…"
              rows={5}
              aria-label={`Text of source ${i + 1}`}
            />
          </div>
        ))}
        {sources.length < 10 && (
          <button
            onClick={() => {
              setExample(null)
              setSources((all) => [...all, { name: `Source ${all.length + 1}`, text: '' }])
            }}
          >
            + Add source
          </button>
        )}

        <PipelineSummary pipeline={pipeline} catalog={catalog} check={check} onEdit={() => onMode('pipeline')} />
        <div className="row">
          <label className="field">
            <span>Max hops</span>
            <select value={maxHops} onChange={(e) => setMaxHops(+e.target.value)}>
              {[2, 3, 4].map((n) => <option key={n} value={n}>{n}</option>)}
            </select>
          </label>
        </div>

        <div className="row">
          <button className="primary grow" onClick={run} disabled={loading || !!problem || !ready}>
            {loading ? <span className="spinner" /> : '▶'} {loading ? 'Extracting sources…' : 'Find paths'}
          </button>
          {loading && <button onClick={() => abortRef.current?.abort()}>Cancel</button>}
        </div>
        {problem && <span className="hint">{problem}</span>}
        {error && <div className="error">{error}</div>}

        {result && (
          <>
            <hr />
            <div className="stats">
              <b>{graph.nodes.length}</b> entities · <b>{graph.links.length}</b> relations ·{' '}
              <b>{result.paths.length}</b> cross-source {result.paths.length === 1 ? 'path' : 'paths'}
            </div>
            <div className="legend">
              {order.map((name) => (
                <span key={name} className="chip">
                  <i style={{ background: sourceColor(order, name) }} />
                  {name}
                </span>
              ))}
              <span className="chip"><i style={{ background: '#334155' }} />several</span>
              <span className="chip dashed">disputed</span>
              <span className="chip" title="How many sources state the relation">
                <i className="count-disc">2</i>sources stating it
              </span>
            </div>

            <SourcesPanel sources={result.profiles ?? []} colorOf={(name) => sourceColor(order, name)} />

            <div className="view-tabs" role="tablist">
              <button role="tab" aria-selected={view === 'paths'} className={view === 'paths' ? 'active' : ''} onClick={() => setView('paths')}>
                Paths <span className="muted">{result.paths.length}</span>
              </button>
              <button role="tab" aria-selected={view === 'insights'} className={view === 'insights' ? 'active' : ''} onClick={() => setView('insights')}>
                Insights{' '}
                {!!result.insights?.bottlenecks.length && (
                  <span className="muted">{result.insights.bottlenecks.length} bottleneck{result.insights.bottlenecks.length === 1 ? '' : 's'}</span>
                )}
              </button>
            </div>

            {view === 'insights' && result.insights && (
              <InsightsPanel
                insights={result.insights}
                picked={insightPick?.key ?? null}
                onPick={(p) => {
                  setInsightPick(p)
                  if (p) setPicked(null)
                }}
                byCluster={byCluster}
                onByCluster={setByCluster}
              />
            )}

            {view === 'paths' && result.paths.length === 0 && (
              <div className="details muted">
                No path joins these sources. They may not share an entity, or name it differently; an embedding
                linker in the pipeline config merges synonyms.
              </div>
            )}

            {view === 'paths' && <div className="paths">
              {result.paths.map((p, i) => (
                <div key={i} className={`path ${picked === i ? 'picked' : ''}`}>
                  <button className="chain" onClick={() => {
                      setPicked(picked === i ? null : i)
                      setInsightPick(null)
                    }} aria-expanded={picked === i}>
                    {p.nodes.map((n, j) => (
                      <span key={j}>
                        {j > 0 && (
                          <code className="hop">{p.hops[j - 1].reversed ? `←${linkLabel(p.hops[j - 1])}─` : `─${linkLabel(p.hops[j - 1])}→`}</code>
                        )}
                        <span className="node"><i style={{ background: typeColor(n.type) }} />{n.name}</span>
                      </span>
                    ))}
                    <span className="path-meta">
                      {p.shape !== 'chain' && (
                        <span className="badge shape" title={SHAPE_HELP[p.shape](p.nodes)}>
                          {SHAPE_LABEL[p.shape]}
                        </span>
                      )}
                      {p.strength !== null && <span className="badge" title="Strength of the weakest hop (summed scores of its sources)">strength {p.strength.toFixed(1)}</span>}
                      {p.contradicted && <span className="badge warn" title="A hop is the weaker side of a dispute">⚠ contradicted by stronger evidence</span>}
                      {!p.contradicted && p.disputed && <span className="badge warn" title="A hop is disputed by another source">⚠ disputed</span>}
                    </span>
                    {p.effect_label && (
                      <span className={`effect ${p.effect_label === 'may alleviate' ? 'good' : p.effect_label === 'may worsen' ? 'bad' : ''}`} title="Product of the signs of each hop; a hypothesis, not a finding">
                        {p.nodes[0].name} {p.effect_label} {p.nodes[p.nodes.length - 1].name}
                      </span>
                    )}
                  </button>
                  {picked === i && (
                    <div className="evidence">
                      {p.hops.map((h, j) => (
                        <div key={j}>
                          <div className="hop-title">
                            {h.subject_qualifier && <span className="qual">{qualifierMark(h.subject_qualifier)}</span>}
                            {h.subject} <code>{h.predicate}</code>{' '}
                            {h.object_qualifier && <span className="qual">{qualifierMark(h.object_qualifier)}</span>}
                            {h.object}
                          </div>
                          {h.evidence.map((ev, k) => (
                            <blockquote key={k} style={{ borderColor: sourceColor(order, ev.source) }}>
                              <span className="muted">{ev.source}:</span> {ev.sentence}
                            </blockquote>
                          ))}
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              ))}
            </div>}
          </>
        )}
      </aside>

      <main className="canvas">
        <GraphView
          graph={graph}
          selected={selected}
          onSelect={setSelected}
          search=""
          showLinkLabels
          linkDistance={110}
          repulsion={300}
          fitSignal={fitSignal}
          highlight={highlight}
          linkColorOf={linkColor}
          nodeColorOf={nodeColor}
          emptyMessage={<p>Add two or more sources and press <b>▶ Find paths</b>.</p>}
        />
      </main>
    </div>
  )
}
