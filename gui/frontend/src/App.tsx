import { useEffect, useMemo, useRef, useState } from 'react'
import { extract, getConfig, type Config, type Extraction } from './api'
import DiscoverPage from './DiscoverPage'
import GraphView from './GraphView'
import ModeTabs, { type Mode } from './ModeTabs'
import { assignCurvature, endId, fromJSON, mergeGraph, typeColor, type Graph } from './graph'

const SAMPLE =
  'Genes are made of DNA and are found in the cell nucleus. ' +
  'The INS gene makes insulin, a protein that lowers blood sugar. ' +
  'Insulin is produced in the pancreas. ' +
  'A mutation in the CFTR gene causes cystic fibrosis, a disease that affects the lungs.'

const EMPTY: Graph = { nodes: [], links: [] }

export default function App() {
  const [mode, setMode] = useState<Mode>('extract')
  const [config, setConfig] = useState<Config | null>(null)
  const [backendError, setBackendError] = useState<string | null>(null)
  const [text, setText] = useState(SAMPLE)
  const [model, setModel] = useState('')
  const [effort, setEffort] = useState('')
  const [append, setAppend] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [graph, setGraph] = useState<Graph>(EMPTY)
  const [last, setLast] = useState<Extraction | null>(null)
  const [selected, setSelected] = useState<string | null>(null)
  const [search, setSearch] = useState('')
  const [showLinkLabels, setShowLinkLabels] = useState(true)
  const [linkDistance, setLinkDistance] = useState(90)
  const [repulsion, setRepulsion] = useState(250)
  const [fitSignal, setFitSignal] = useState(0)
  const abortRef = useRef<AbortController | null>(null)

  useEffect(() => {
    getConfig()
      .then((c) => {
        setConfig(c)
        setModel(c.default_model)
      })
      .catch((e) => setBackendError(String(e.message ?? e)))
  }, [])

  const selectedModel = config?.models.find((option) => option.id === model)

  async function run() {
    if (!text.trim() || !selectedModel || loading) return
    abortRef.current = new AbortController()
    setLoading(true)
    setError(null)
    try {
      const res = await extract(text, model, effort || null, abortRef.current.signal)
      setLast(res.extraction)
      setGraph((g) => assignCurvature(append ? mergeGraph(g, res.graph) : fromJSON(res.graph)))
      if (!append) setSelected(null)
      setTimeout(() => setFitSignal((n) => n + 1), 1200)
    } catch (e) {
      if ((e as Error).name !== 'AbortError') setError((e as Error).message)
    } finally {
      setLoading(false)
    }
  }

  const types = useMemo(() => {
    const counts = new Map<string, number>()
    for (const n of graph.nodes) counts.set(n.type, (counts.get(n.type) ?? 0) + 1)
    return [...counts.entries()].sort((a, b) => b[1] - a[1])
  }, [graph])

  const sel = graph.nodes.find((n) => n.id === selected)
  const outgoing = graph.links.filter((l) => endId(l.source) === selected)
  const incoming = graph.links.filter((l) => endId(l.target) === selected)

  function unpinAll() {
    // force-graph owns and mutates these node objects (x/y/fx/fy) itself.
    for (const n of graph.nodes) {
      n.fx = undefined
      n.fy = undefined
    }
    setGraph({ ...graph })
  }

  function download() {
    const data = {
      nodes: graph.nodes.map(({ id, type }) => ({ id, type })),
      links: graph.links.map((l) => ({ source: endId(l.source), target: endId(l.target), predicate: l.predicate })),
    }
    const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }))
    const a = Object.assign(document.createElement('a'), { href: url, download: 'graph.json' })
    a.click()
    URL.revokeObjectURL(url)
  }

  if (mode === 'discover') return <DiscoverPage config={config} backendError={backendError} onMode={setMode} />

  return (
    <div className="app">
      <aside className="panel">
        <header>
          <h1>Graph Extraction</h1>
          <ModeTabs mode="extract" onMode={setMode} />
        </header>

        {backendError && <div className="error">Backend unreachable: {backendError}</div>}

        <label className="field">
          <span>Text</span>
          <textarea
            value={text}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) run()
            }}
            placeholder="Paste or write text to extract a knowledge graph from…"
            rows={10}
          />
        </label>

        <div className="row">
          <label className="field grow">
            <span>Model</span>
            <select
              value={model}
              onChange={(e) => {
                setModel(e.target.value)
                setEffort('')
              }}
              disabled={!config}
            >
              {config?.models.map((option) => (
                <option key={option.id} value={option.id}>{option.label}</option>
              ))}
            </select>
          </label>
          {selectedModel && selectedModel.efforts.length > 0 && (
            <label className="field">
              <span>Effort</span>
              <select value={effort} onChange={(e) => setEffort(e.target.value)}>
                <option value="">default</option>
                {selectedModel.efforts.map((option) => <option key={option}>{option}</option>)}
              </select>
            </label>
          )}
        </div>

        <label className="check">
          <input type="checkbox" checked={append} onChange={(e) => setAppend(e.target.checked)} />
          Add to current graph instead of replacing it
        </label>

        <div className="row">
          <button className="primary grow" onClick={run} disabled={loading || !selectedModel || !text.trim()}>
            {loading ? <span className="spinner" /> : '▶'} {loading ? 'Extracting…' : 'Extract'}
          </button>
          {loading && <button onClick={() => abortRef.current?.abort()}>Cancel</button>}
        </div>
        <span className="hint">⌘/Ctrl + Enter to run</span>

        {error && <div className="error">{error}</div>}

        {graph.nodes.length > 0 && (
          <>
            <hr />
            <div className="stats">
              <b>{graph.nodes.length}</b> entities · <b>{graph.links.length}</b> relations
              {last && <span className="muted"> (last run: {last.entities.length}/{last.relations.length})</span>}
            </div>

            <div className="legend">
              {types.map(([t, c]) => (
                <span key={t} className="chip">
                  <i style={{ background: typeColor(t) }} />
                  {t} <span className="muted">{c}</span>
                </span>
              ))}
            </div>

            <input
              className="search"
              placeholder="Search entities…"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />

            <details open>
              <summary>Layout</summary>
              <label className="slider">
                <span>Link distance</span>
                <input type="range" min={20} max={300} value={linkDistance} onChange={(e) => setLinkDistance(+e.target.value)} />
              </label>
              <label className="slider">
                <span>Repulsion</span>
                <input type="range" min={20} max={1200} value={repulsion} onChange={(e) => setRepulsion(+e.target.value)} />
              </label>
              <label className="check">
                <input type="checkbox" checked={showLinkLabels} onChange={(e) => setShowLinkLabels(e.target.checked)} />
                Show relation labels
              </label>
              <div className="row wrap">
                <button onClick={() => setFitSignal((n) => n + 1)}>Fit</button>
                <button onClick={unpinAll}>Unpin all</button>
                <button onClick={download}>Download JSON</button>
                <button
                  className="danger"
                  onClick={() => {
                    setGraph(EMPTY)
                    setSelected(null)
                    setLast(null)
                  }}
                >
                  Clear
                </button>
              </div>
            </details>

            {sel && (
              <div className="details">
                <h2>
                  <i style={{ background: typeColor(sel.type) }} />
                  {sel.id}
                </h2>
                <span className="muted">{sel.type}</span>
                {outgoing.length > 0 && <h3>Outgoing</h3>}
                {outgoing.map((l) => (
                  <button key={l.predicate + endId(l.target)} className="rel" onClick={() => setSelected(endId(l.target))}>
                    <code>{l.predicate}</code> → {endId(l.target)}
                  </button>
                ))}
                {incoming.length > 0 && <h3>Incoming</h3>}
                {incoming.map((l) => (
                  <button key={l.predicate + endId(l.source)} className="rel" onClick={() => setSelected(endId(l.source))}>
                    {endId(l.source)} → <code>{l.predicate}</code>
                  </button>
                ))}
              </div>
            )}
          </>
        )}
      </aside>

      <main className="canvas">
        <GraphView
          graph={graph}
          selected={selected}
          onSelect={setSelected}
          search={search}
          showLinkLabels={showLinkLabels}
          linkDistance={linkDistance}
          repulsion={repulsion}
          fitSignal={fitSignal}
        />
      </main>
    </div>
  )
}
