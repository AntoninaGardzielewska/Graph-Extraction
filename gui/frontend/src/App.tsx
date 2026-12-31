import { useEffect, useMemo, useRef, useState } from 'react'
import { checkPipeline, extract, getCatalog, type Catalog, type CheckResult, type Extraction, type PipelineConfig, type Source } from './api'
import DiscoverPage from './DiscoverPage'
import GraphView from './GraphView'
import ModeTabs, { type Mode } from './ModeTabs'
import PipelinePage from './PipelinePage'
import PipelineSummary from './PipelineSummary'
import SourcesPanel from './SourcesPanel'
import { loadPipeline, savePipeline } from './pipeline'
import { assignCurvature, endId, fromJSON, mergeGraph, typeColor, type Graph } from './graph'

const SAMPLE =
  'Genes are made of DNA and are found in the cell nucleus. ' +
  'The INS gene makes insulin, a protein that lowers blood sugar. ' +
  'Insulin is produced in the pancreas. ' +
  'A mutation in the CFTR gene causes cystic fibrosis, a disease that affects the lungs.'

const EMPTY: Graph = { nodes: [], links: [] }

export default function App() {
  const [mode, setMode] = useState<Mode>('extract')
  const [catalog, setCatalog] = useState<Catalog | null>(null)
  const [backendError, setBackendError] = useState<string | null>(null)
  // The pipeline every page runs, built in the Pipeline tab and remembered in this browser.
  const [pipeline, setPipeline] = useState<PipelineConfig | null>(loadPipeline)
  // The latest check result and the pipeline it was for (stale results are ignored).
  const [checked, setChecked] = useState<{ key: string; result: CheckResult } | null>(null)
  const [text, setText] = useState(SAMPLE)
  const [append, setAppend] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [graph, setGraph] = useState<Graph>(EMPTY)
  const [last, setLast] = useState<Extraction | null>(null)
  // Sources behind the graph, with their study parameters (kept out of the graph itself).
  const [sources, setSources] = useState<Source[]>([])
  const [selected, setSelected] = useState<string | null>(null)
  const [search, setSearch] = useState('')
  const [showLinkLabels, setShowLinkLabels] = useState(true)
  const [linkDistance, setLinkDistance] = useState(90)
  const [repulsion, setRepulsion] = useState(250)
  const [fitSignal, setFitSignal] = useState(0)
  const abortRef = useRef<AbortController | null>(null)

  useEffect(() => {
    getCatalog()
      .then((c) => {
        setCatalog(c)
        setPipeline((p) => p ?? structuredClone(c.default_pipeline))
      })
      .catch((e) => setBackendError(String(e.message ?? e)))
  }, [])

  // Remember the pipeline and ask the backend what's wrong with it (debounced).
  useEffect(() => {
    if (!pipeline) return
    savePipeline(pipeline)
    const key = JSON.stringify(pipeline)
    const ctrl = new AbortController()
    const t = setTimeout(() => {
      checkPipeline(pipeline, ctrl.signal)
        .then((result) => setChecked({ key, result }))
        .catch((e) => {
          if ((e as Error).name !== 'AbortError')
            setChecked({ key, result: { errors: [{ path: '', message: String((e as Error).message) }], yaml: '' } })
        })
    }, 250)
    return () => {
      clearTimeout(t)
      ctrl.abort()
    }
  }, [pipeline])

  const check = checked && checked.key === JSON.stringify(pipeline) ? checked.result : null
  const ready = !!pipeline && !!check && check.errors.length === 0

  async function run() {
    if (!text.trim() || !pipeline || !ready || loading) return
    abortRef.current = new AbortController()
    setLoading(true)
    setError(null)
    try {
      const res = await extract(text, pipeline, abortRef.current.signal)
      setLast(res.extraction)
      setSources((known) => (append ? [...known.filter((s) => !res.sources.some((r) => r.name === s.name)), ...res.sources] : res.sources))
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

  if (mode === 'pipeline')
    return (
      <PipelinePage
        catalog={catalog}
        pipeline={pipeline ?? {}}
        onChange={setPipeline}
        check={check}
        backendError={backendError}
        onMode={setMode}
      />
    )
  if (mode === 'discover')
    return (
      <DiscoverPage
        pipeline={pipeline}
        catalog={catalog}
        check={check}
        ready={ready}
        backendError={backendError}
        onMode={setMode}
      />
    )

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

        <PipelineSummary pipeline={pipeline} catalog={catalog} check={check} onEdit={() => setMode('pipeline')} />

        <label className="check">
          <input type="checkbox" checked={append} onChange={(e) => setAppend(e.target.checked)} />
          Add to current graph instead of replacing it
        </label>

        <div className="row">
          <button className="primary grow" onClick={run} disabled={loading || !ready || !text.trim()}>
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

            <SourcesPanel sources={sources} />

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
                    setSources([])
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
