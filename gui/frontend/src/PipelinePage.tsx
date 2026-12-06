import { Fragment, useMemo, useState, type DragEvent, type ReactNode } from 'react'
import type { BlockInfo, Catalog, CheckResult, Idea, ParamInfo, PipelineConfig, Spec } from './api'
import ModeTabs, { type Mode } from './ModeTabs'
import {
  addOntology, findBlock, getSpec, MAIN_STAGES, OPTIONAL, PALETTE_STAGES, problemsAt, setOptions, setSpec,
  STAGE_COLOR, STAGE_LABEL, swapSpec, usedBlocks,
} from './pipeline'

type Props = {
  catalog: Catalog | null
  pipeline: PipelineConfig
  onChange: (p: PipelineConfig) => void
  check: CheckResult | null
  backendError: string | null
  onMode: (m: Mode) => void
}

type Dragged = { stage: string; name: string }
const DRAG_TYPE = 'application/x-pipeline-block'

const fmt = (v: unknown) => (Array.isArray(v) ? v.join(', ') : typeof v === 'object' && v ? JSON.stringify(v) : String(v))

export default function PipelinePage({ catalog, pipeline, onChange, check, backendError, onMode }: Props) {
  const [selected, setSelected] = useState<string>('extractor')
  const [dragging, setDragging] = useState<Dragged | null>(null)
  const [filter, setFilter] = useState('')
  const [hint, setHint] = useState<string | null>(null)
  const errors = check?.errors ?? []
  const used = useMemo(() => usedBlocks(pipeline), [pipeline])

  /** Put a block into the slot at ``path`` (or add an ontology). */
  function place(path: string, stage: string, name: string) {
    const block = findBlock(catalog, stage, name)
    if (!block) return
    setHint(null)
    if (stage === 'ontology' && path === 'ontologies') {
      const next = addOntology(pipeline, swapSpec(undefined, block))
      onChange(next)
      setSelected(`ontologies[${next.ontologies!.length - 1}]`)
      return
    }
    onChange(setSpec(pipeline, path, swapSpec(getSpec(pipeline, path), block)))
    setSelected(path)
  }

  /** Where a clicked palette block goes: the obvious slot for its stage. */
  function slotFor(stage: string): string | null {
    if ((MAIN_STAGES as readonly string[]).includes(stage)) return stage
    for (const s of MAIN_STAGES) {
      const block = findBlock(catalog, s, getSpec(pipeline, s)?.name)
      if (stage === 'ontology' && block?.ontologies) return 'ontologies'
      if (block?.params.some((p) => p.kind === 'block' && p.stage === stage)) {
        return `${s}.${block.params.find((p) => p.stage === stage)!.name}`
      }
    }
    return null
  }

  function clickPalette(block: BlockInfo) {
    const path = slotFor(block.stage)
    if (path) place(path, block.stage, block.name)
    else
      setHint(
        block.stage === 'ontology'
          ? 'Ontologies plug into a linker that supports them: put the embedding linker in first.'
          : `No block in the pipeline takes a ${STAGE_LABEL[block.stage].toLowerCase()} right now.`,
      )
  }

  function remove(path: string, stage: string) {
    if (path.startsWith('ontologies[')) onChange(setSpec(pipeline, path, undefined))
    else if (OPTIONAL.has(stage)) onChange(setSpec(pipeline, path, { name: 'none' }))
    else onChange(setSpec(pipeline, path, undefined)) // nested: back to its default
    setSelected(stage === 'ontology' ? 'linker' : path.split('.')[0].replace(/\[.*/, ''))
  }

  // -- drag and drop ------------------------------------------------------

  const accepts = (stage: string) => dragging?.stage === stage
  const dropProps = (path: string, stage: string) => ({
    onDragOver: (e: DragEvent) => {
      if (accepts(stage)) e.preventDefault()
    },
    onDrop: (e: DragEvent) => {
      e.preventDefault()
      const data = JSON.parse(e.dataTransfer.getData(DRAG_TYPE) || 'null') as Dragged | null
      if (data && data.stage === stage) place(path, data.stage, data.name)
      setDragging(null)
    },
  })

  // -- canvas pieces ------------------------------------------------------

  // Render functions, not components: inner components would be new types on
  // every render, so React would replace the dragged element mid-drag.
  function card(path: string, stage: string): ReactNode {
    const spec = getSpec(pipeline, path)
    const block = findBlock(catalog, stage, spec?.name)
    const problems = problemsAt(errors, path)
    const off = spec?.name === 'none'
    const removable = path.startsWith('ontologies[') || (OPTIONAL.has(stage) && !off) || path.includes('.')
    return (
      <div
        className={`block-card ${selected === path ? 'selected' : ''} ${problems.length ? 'invalid' : ''} ${off ? 'off' : ''}`}
        style={{ ['--stage' as string]: STAGE_COLOR[stage] }}
        onClick={(e) => {
          e.stopPropagation()
          setSelected(path)
        }}
        role="button"
        tabIndex={0}
        aria-label={`${STAGE_LABEL[stage]}: ${spec?.name ?? 'default'}`}
        onKeyDown={(e) => {
          if (e.key === 'Enter' || e.key === ' ') setSelected(path)
        }}
      >
        <div className="block-head">
          <span className="block-stage">{STAGE_LABEL[stage]}</span>
          {removable && (
            <button
              className="block-x"
              aria-label={`Remove ${spec?.name}`}
              title={OPTIONAL.has(stage) && !path.includes('.') ? 'Switch this stage off' : 'Remove'}
              onClick={(e) => {
                e.stopPropagation()
                remove(path, stage)
              }}
            >
              ✕
            </button>
          )}
        </div>
        <div className="block-name">{off ? 'off' : spec?.name}</div>
        {block && !off && <div className="block-summary">{block.summary}</div>}
        {spec && block && setOptions(spec, block).length > 0 && (
          <div className="block-opts">
            {setOptions(spec, block).map(([k, v]) => (
              <span key={k} className="opt">
                {k}: <b>{fmt(v)}</b>
              </span>
            ))}
          </div>
        )}
        {problems.length > 0 && <div className="block-problem">⚠ {problems[0].message}</div>}
        {block?.params
          .filter((p) => p.kind === 'block' && p.stage)
          .map((p) => (
            <Fragment key={p.name}>{nested(`${path}.${p.name}`, p.stage!, p.name)}</Fragment>
          ))}
        {/* Also when the linker can't take them, so leftover ontologies can be removed. */}
        {(block?.ontologies || (path === 'linker' && (pipeline.ontologies?.length ?? 0) > 0)) && ontologies()}
      </div>
    )
  }

  function nested(path: string, stage: string, label: string): ReactNode {
    const spec = getSpec(pipeline, path)
    return (
      <div className={`nested-slot ${accepts(stage) ? 'can-drop' : ''}`} {...dropProps(path, stage)}>
        <span className="nested-label">{label}</span>
        {spec ? (
          card(path, stage)
        ) : (
          <button className="ghost-slot" onClick={(e) => { e.stopPropagation(); setHint(`Drag a ${STAGE_LABEL[stage].toLowerCase()} here, or click one in the palette.`) }}>
            default · drop a {STAGE_LABEL[stage].toLowerCase()} here
          </button>
        )}
      </div>
    )
  }

  function ontologies(): ReactNode {
    const list = pipeline.ontologies ?? []
    return (
      <div className={`nested-slot ${accepts('ontology') ? 'can-drop' : ''}`} {...dropProps('ontologies', 'ontology')}>
        <span className="nested-label">ontologies</span>
        {list.map((_, i) => (
          <Fragment key={i}>{card(`ontologies[${i}]`, 'ontology')}</Fragment>
        ))}
        <div className="ghost-slot">{list.length ? '+ drop another ontology' : 'none · drop an ontology here'}</div>
      </div>
    )
  }

  function slot(stage: string): ReactNode {
    return (
      <div className={`stage-slot ${accepts(stage) ? 'can-drop' : ''}`} {...dropProps(stage, stage)}>
        <div className="slot-title">
          <span className="dot" style={{ background: STAGE_COLOR[stage] }} />
          {STAGE_LABEL[stage]}
        </div>
        <div className="slot-desc">{catalog?.stages.find((s) => s.stage === stage)?.description}</div>
        {getSpec(pipeline, stage) ? (
          card(stage, stage)
        ) : (
          <div className="ghost-slot">drop a {STAGE_LABEL[stage].toLowerCase()} here</div>
        )}
      </div>
    )
  }

  // -- palette ------------------------------------------------------------

  const q = filter.trim().toLowerCase()
  const matches = (b: { name: string; summary: string }) => !q || `${b.name} ${b.summary}`.toLowerCase().includes(q)

  function paletteItem(block: BlockInfo): ReactNode {
    const inUse = used.has(`${block.stage}:${block.name}`)
    return (
      <div
        key={block.name}
        className={`palette-item ${block.available ? '' : 'unavailable'} ${inUse ? 'in-use' : ''}`}
        style={{ ['--stage' as string]: STAGE_COLOR[block.stage] }}
        draggable={block.available}
        onDragStart={(e) => {
          e.dataTransfer.setData(DRAG_TYPE, JSON.stringify({ stage: block.stage, name: block.name }))
          e.dataTransfer.effectAllowed = 'copy'
          setDragging({ stage: block.stage, name: block.name })
        }}
        onDragEnd={() => setDragging(null)}
        onClick={() => block.available && clickPalette(block)}
        role="button"
        tabIndex={block.available ? 0 : -1}
        aria-disabled={!block.available}
        onKeyDown={(e) => {
          if ((e.key === 'Enter' || e.key === ' ') && block.available) clickPalette(block)
        }}
        title={block.available ? 'Drag into the pipeline, or click to use it' : undefined}
      >
        <div className="palette-name">
          {block.name}
          {inUse && <span className="badge">in use</span>}
          {!block.available && <span className="badge warn">needs {block.extra ?? block.requires.join(', ')}</span>}
        </div>
        <div className="palette-summary">{block.summary}</div>
      </div>
    )
  }

  function ideaItem(idea: Idea): ReactNode {
    return (
      <details key={idea.name} className="palette-item idea" style={{ ['--stage' as string]: STAGE_COLOR[idea.stage] }}>
        <summary>
          <span className="palette-name">
            {idea.name} <span className="badge idea-badge">idea</span>
          </span>
          <span className="palette-summary">{idea.summary}</span>
        </summary>
        <p className="muted">Why: {idea.why}</p>
      </details>
    )
  }

  const palette = PALETTE_STAGES.map((stage) => {
    const blocks = (catalog?.blocks ?? []).filter((b) => b.stage === stage && matches(b))
    const ideas = (catalog?.ideas ?? []).filter((i) => i.stage === stage && matches(i))
    if (!blocks.length && !ideas.length) return null
    return (
      <section key={stage} className="palette-group">
        <h3>
          <span className="dot" style={{ background: STAGE_COLOR[stage] }} />
          {STAGE_LABEL[stage]}
          <span className="muted count">
            {blocks.length} built{ideas.length ? ` · ${ideas.length} idea${ideas.length > 1 ? 's' : ''}` : ''}
          </span>
        </h3>
        {stage === 'sink' && <div className="palette-item fixed">The GUI draws the graph itself; files are written by the CLI.</div>}
        {blocks.map(paletteItem)}
        {ideas.map(ideaItem)}
      </section>
    )
  })

  // -- inspector ----------------------------------------------------------

  const selSpec = getSpec(pipeline, selected)
  const selStage = selected.startsWith('ontologies[') ? 'ontology' : selected.includes('.')
    ? findBlock(catalog, selected.split('.')[0], getSpec(pipeline, selected.split('.')[0])?.name)?.params.find((p) => p.name === selected.split('.').pop())?.stage ?? ''
    : selected
  const selBlock = findBlock(catalog, selStage, selSpec?.name)

  function setOption(name: string, value: unknown) {
    if (!selSpec) return
    const next: Spec = { ...selSpec }
    if (value === undefined) delete next[name]
    else next[name] = value
    onChange(setSpec(pipeline, selected, next))
  }

  function download() {
    const url = URL.createObjectURL(new Blob([check?.yaml ?? ''], { type: 'text/yaml' }))
    const a = Object.assign(document.createElement('a'), { href: url, download: 'pipeline.yaml' })
    a.click()
    URL.revokeObjectURL(url)
  }

  return (
    <div className="pipeline-page" onDragEnd={() => setDragging(null)}>
      <aside className="panel palette">
        <header>
          <h1>Graph Extraction</h1>
          <ModeTabs mode="pipeline" onMode={onMode} />
        </header>
        {backendError && <div className="error">Backend unreachable: {backendError}</div>}
        <p className="muted intro">
          Your building blocks. Drag one into the pipeline, or click it. <b>Ideas</b> are blocks worth adding to the
          package.
        </p>
        <input className="search" placeholder="Filter blocks…" value={filter} onChange={(e) => setFilter(e.target.value)} />
        {palette}
      </aside>

      <main className="pipeline-main" onClick={() => setHint(null)}>
        <div className="flow">
          <div className="endpoint">Text</div>
          {MAIN_STAGES.map((s) => (
            <FlowStep key={s}>{slot(s)}</FlowStep>
          ))}
          <FlowStep>
            <div className="endpoint">Graph</div>
          </FlowStep>
        </div>
        {hint && <div className="hint-box">{hint}</div>}

        <div className="below-flow">
          <section className="problems">
            <h3>Check</h3>
            {!check && <span className="muted">Checking…</span>}
            {check && errors.length === 0 && <span className="ok">✓ Ready to run</span>}
            {errors.map((e) => (
              <button key={e.path + e.message} className="problem" onClick={() => setSelected(errorBlockPath(e.path))}>
                <code>{e.path}</code> {e.message}
              </button>
            ))}
          </section>
          <section className="yaml">
            <h3>
              Config (YAML)
              <span className="row">
                <button onClick={() => navigator.clipboard?.writeText(check?.yaml ?? '')}>Copy</button>
                <button onClick={download}>Download</button>
                <button className="danger" onClick={() => catalog && onChange(structuredClone(catalog.default_pipeline))}>Reset</button>
              </span>
            </h3>
            <pre>{check?.yaml ?? ''}</pre>
            <p className="muted">The same file runs from the CLI: <code>graph-extraction pipeline.yaml input.txt</code> (add a sink).</p>
          </section>
        </div>
      </main>

      <aside className="panel inspector">
        {selSpec && selBlock ? (
          <>
            <h2>
              <span className="dot" style={{ background: STAGE_COLOR[selStage] }} />
              {selBlock.name}
              <span className="muted">{STAGE_LABEL[selStage]}</span>
            </h2>
            <p className="muted">{selBlock.summary}</p>
            {!selBlock.available && (
              <div className="error">
                Needs the <b>{selBlock.extra}</b> extra, which this server doesn't have. With Docker:{' '}
                <code>GUI_EXTRAS={selBlock.extra} docker compose up --build</code>
              </div>
            )}
            {selBlock.params.filter((p) => p.kind !== 'block').length === 0 && <p className="muted">No options.</p>}
            {Object.keys(selSpec)
              .filter((k) => k !== 'name' && !selBlock.params.some((p) => p.name === k))
              .map((k) => (
                <div key={k} className="field opt-field invalid">
                  <span>
                    <b>{k}</b> <span className="req">not an option of {selBlock.name}</span>
                  </span>
                  <div className="row">
                    <code className="grow">{fmt(selSpec[k])}</code>
                    <button onClick={() => setOption(k, undefined)}>Remove</button>
                  </div>
                </div>
              ))}
            {selBlock.params
              .filter((p) => p.kind !== 'block' && p.kind !== 'blocks')
              .map((p) => (
                <Field
                  key={p.name}
                  param={p}
                  value={selSpec[p.name]}
                  onChange={(v) => setOption(p.name, v)}
                  problem={problemsAt(errors, `${selected}.${p.name}`)[0]?.message}
                  suggestions={suggestionsFor(catalog, selStage, selSpec, p)}
                />
              ))}
          </>
        ) : (
          <p className="muted">Click a block in the pipeline to see and change its options.</p>
        )}
      </aside>
    </div>
  )
}

function FlowStep({ children }: { children: ReactNode }) {
  return (
    <>
      <div className="flow-arrow" aria-hidden>→</div>
      {children}
    </>
  )
}

/** The block a problem belongs to: "extractor.llm.modle" -> "extractor.llm". */
function errorBlockPath(path: string): string {
  const parts = path.split('.')
  return parts.length > 1 && !['llm', 'embedder'].includes(parts[parts.length - 1]) ? parts.slice(0, -1).join('.') : path
}

/** Values to offer for an option, e.g. the configured models of an LLM provider. */
function suggestionsFor(catalog: Catalog | null, stage: string, spec: Spec, p: ParamInfo): string[] {
  if (stage !== 'llm' || !catalog) return []
  const models = catalog.models.filter((m) => m.provider === spec.name)
  if (p.name === 'model') return models.map((m) => m.model)
  if (p.name === 'effort') {
    const model = models.find((m) => m.model === (spec.model ?? p.default)) ?? models[0]
    return model?.efforts ?? []
  }
  return []
}

function Field({
  param: p, value, onChange, problem, suggestions,
}: {
  param: ParamInfo
  value: unknown
  onChange: (v: unknown) => void
  problem?: string
  suggestions: string[]
}) {
  const id = `opt-${p.name}`
  const placeholder = p.default === null || p.default === undefined ? (p.required ? 'required' : 'not set') : fmt(p.default)
  let input: ReactNode
  if (p.kind === 'bool') {
    const checked = value === undefined ? Boolean(p.default) : Boolean(value)
    input = (
      <input id={id} type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked === p.default ? undefined : e.target.checked)} />
    )
  } else if (p.kind === 'choice' || (p.name === 'effort' && suggestions.length)) {
    const options = p.kind === 'choice' ? (p.choices ?? []).map(String) : suggestions
    input = (
      <select id={id} value={value === undefined ? '' : String(value)} onChange={(e) => onChange(e.target.value === '' ? undefined : e.target.value)}>
        <option value="">default ({placeholder})</option>
        {options.map((o) => <option key={o} value={o}>{o}</option>)}
      </select>
    )
  } else if (p.kind === 'int' || p.kind === 'float') {
    input = (
      <input
        id={id}
        type="number"
        step={p.kind === 'int' ? 1 : 'any'}
        value={value === undefined || value === null ? '' : String(value)}
        placeholder={placeholder}
        onChange={(e) => {
          const raw = e.target.value
          if (raw === '') return onChange(undefined)
          const n = p.kind === 'int' ? parseInt(raw, 10) : parseFloat(raw)
          if (!Number.isNaN(n)) onChange(n)
        }}
      />
    )
  } else if (p.kind === 'list') {
    input = (
      <input
        id={id}
        value={Array.isArray(value) ? value.join(', ') : ''}
        placeholder={Array.isArray(p.default) && p.default.length ? fmt(p.default) : 'comma-separated, e.g. GENE, DISEASE'}
        onChange={(e) => {
          const items = e.target.value.split(',').map((s) => s.trim()).filter(Boolean)
          onChange(items.length ? items : undefined)
        }}
      />
    )
  } else {
    const list = suggestions.length ? `${id}-list` : undefined
    input = (
      <>
        <input
          id={id}
          list={list}
          value={value === undefined || value === null ? '' : String(value)}
          placeholder={placeholder}
          onChange={(e) => onChange(e.target.value === '' && !p.required ? undefined : e.target.value)}
        />
        {list && (
          <datalist id={list}>
            {suggestions.map((s) => <option key={s} value={s} />)}
          </datalist>
        )}
      </>
    )
  }
  return (
    <label className={`field opt-field ${problem ? 'invalid' : ''} ${p.kind === 'bool' ? 'bool' : ''}`} htmlFor={id}>
      <span>
        <b>{p.name}</b>
        {p.required && <span className="req"> required</span>}
      </span>
      {input}
      {p.description && <small className="muted">{p.description}</small>}
      {problem && <small className="field-error">{problem}</small>}
    </label>
  )
}
