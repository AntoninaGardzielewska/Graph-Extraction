import type { BlockInfo, Catalog, PipelineConfig, Problem, Spec } from './api'

/** Main pipeline stages, in order. Nested blocks (llm, embedder) sit inside them. */
export const MAIN_STAGES = ['profiler', 'chunker', 'entities', 'extractor', 'linker'] as const
export const PALETTE_STAGES = ['profiler', 'chunker', 'entities', 'extractor', 'linker', 'llm', 'embedder', 'ontology', 'sink'] as const

export const STAGE_LABEL: Record<string, string> = {
  profiler: 'Source profiler',
  chunker: 'Chunker',
  entities: 'Entity finder',
  extractor: 'Extractor',
  linker: 'Linker',
  llm: 'Language model',
  embedder: 'Embedder',
  ontology: 'Ontology',
  sink: 'Output',
}

export const STAGE_COLOR: Record<string, string> = {
  profiler: '#14b8a6',
  chunker: '#0ea5e9',
  entities: '#f97316',
  extractor: '#6366f1',
  linker: '#10b981',
  llm: '#8b5cf6',
  embedder: '#f59e0b',
  ontology: '#ec4899',
  sink: '#64748b',
}

/** Stages that may be switched off (their "none" block). */
export const OPTIONAL = new Set(['profiler', 'chunker', 'entities', 'linker'])

// -- paths: "extractor", "extractor.llm", "ontologies[0]" (as in backend errors)

type Segment = { key: string; index?: number }

function segments(path: string): Segment[] {
  return [...path.matchAll(/([a-z_]+)(?:\[(\d+)\])?/g)].map((m) => ({
    key: m[1],
    index: m[2] === undefined ? undefined : Number(m[2]),
  }))
}

const asSpec = (v: unknown): Spec | undefined =>
  typeof v === 'string' ? { name: v } : v && typeof v === 'object' ? (v as Spec) : undefined

export function getSpec(config: PipelineConfig, path: string): Spec | undefined {
  let cur: unknown = config
  for (const { key, index } of segments(path)) {
    cur = (cur as Record<string, unknown> | undefined)?.[key]
    if (index !== undefined) cur = Array.isArray(cur) ? cur[index] : undefined
  }
  return asSpec(cur)
}

/** A copy of ``config`` with the spec at ``path`` replaced (``undefined`` removes it). */
export function setSpec(config: PipelineConfig, path: string, spec: Spec | undefined): PipelineConfig {
  const next = structuredClone(config) as Record<string, unknown>
  const segs = segments(path)
  let parent: Record<string, unknown> = next
  segs.slice(0, -1).forEach(({ key, index }) => {
    let child = parent[key]
    if (typeof child === 'string') child = parent[key] = { name: child }
    if (index !== undefined) child = (child as unknown[])[index]
    parent = child as Record<string, unknown>
  })
  const { key, index } = segs[segs.length - 1]
  if (index !== undefined) {
    const list = [...((parent[key] as Spec[]) ?? [])]
    if (spec) list[index] = spec
    else list.splice(index, 1)
    if (list.length) parent[key] = list
    else delete parent[key]
  } else if (spec) parent[key] = spec
  else delete parent[key]
  return next as PipelineConfig
}

export function addOntology(config: PipelineConfig, spec: Spec): PipelineConfig {
  return { ...structuredClone(config), ontologies: [...(config.ontologies ?? []), spec] }
}

// -- blocks ---------------------------------------------------------------

export const findBlock = (catalog: Catalog | null, stage: string, name?: string): BlockInfo | undefined =>
  catalog?.blocks.find((b) => b.stage === stage && b.name === name)

// Options of these stages belong to one provider (a Claude model name means
// nothing to Ollama), so swapping one of them starts from its defaults.
const PROVIDER_STAGES = new Set(['llm', 'embedder', 'ontology'])

/** The block to put in a slot. Swapping a chunker, extractor or linker keeps
 * the options the new block also has (e.g. max_chars). */
export function swapSpec(old: Spec | undefined, block: BlockInfo): Spec {
  const spec: Spec = { name: block.name }
  if (old && old.name === block.name) return old
  if (old && !PROVIDER_STAGES.has(block.stage)) {
    for (const p of block.params) if (p.name in old) spec[p.name] = old[p.name]
  }
  for (const p of block.params) if (p.required && !(p.name in spec)) spec[p.name] = ''
  return spec
}

/** Options set to something other than their default, nested blocks left out. */
export function setOptions(spec: Spec, block: BlockInfo | undefined): [string, unknown][] {
  return Object.entries(spec).filter(([k, v]) => {
    if (k === 'name') return false
    const p = block?.params.find((x) => x.name === k)
    if (p?.kind === 'block') return false
    return JSON.stringify(v) !== JSON.stringify(p?.default)
  })
}

export function usedBlocks(config: PipelineConfig): Set<string> {
  const used = new Set<string>()
  const visit = (stage: string, value: unknown) => {
    const spec = asSpec(value)
    if (!spec) return
    used.add(`${stage}:${spec.name}`)
    if (spec.llm) visit('llm', spec.llm)
    if (spec.embedder) visit('embedder', spec.embedder)
  }
  for (const s of MAIN_STAGES) visit(s, config[s])
  for (const o of config.ontologies ?? []) visit('ontology', o)
  return used
}

/** Problems of the block at ``path``; with ``nested`` false, not those of blocks inside it. */
export function problemsAt(errors: Problem[], path: string, nested = true): Problem[] {
  return errors.filter((e) => {
    if (e.path === path) return true
    if (!e.path.startsWith(`${path}.`) && !e.path.startsWith(`${path}[`)) return false
    return nested || !e.path.slice(path.length + 1).includes('.')
  })
}

/** One-line description of a pipeline: "paragraphs → llm (Claude Haiku 5.5) → none". */
export function describePipeline(config: PipelineConfig, catalog: Catalog | null): string[] {
  const parts: string[] = []
  for (const s of MAIN_STAGES) {
    const spec = asSpec(config[s])
    if (!spec) continue
    let label = spec.name
    const llm = asSpec(spec.llm)
    if (llm) {
      // No model set means the block's default model.
      const id = llm.model ?? findBlock(catalog, 'llm', llm.name)?.params.find((p) => p.name === 'model')?.default
      const model = catalog?.models.find((m) => m.provider === llm.name && m.model === id)
      label += ` · ${model?.label ?? id ?? llm.name}`
    }
    if (s === 'linker' && config.ontologies?.length) label += ` · ${config.ontologies.length} ontolog${config.ontologies.length === 1 ? 'y' : 'ies'}`
    parts.push(`${STAGE_LABEL[s]}: ${label}`)
  }
  return parts
}

// -- persistence ----------------------------------------------------------

const KEY = 'graph-extraction.pipeline.v1'

export function loadPipeline(): PipelineConfig | null {
  try {
    const raw = localStorage.getItem(KEY)
    return raw ? (JSON.parse(raw) as PipelineConfig) : null
  } catch {
    return null
  }
}

export function savePipeline(config: PipelineConfig): void {
  try {
    localStorage.setItem(KEY, JSON.stringify(config))
  } catch {
    /* private mode or storage full: the pipeline just isn't remembered */
  }
}
