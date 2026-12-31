export type Entity = { name: string; type: string }
export type Relation = {
  subject: string
  predicate: string
  object: string
  subject_qualifier?: string | null
  object_qualifier?: string | null
}
export type Extraction = { entities: Entity[]; relations: Relation[] }

export type GraphNode = { id: string; type: string; sources?: string[] }
export type GraphLink = {
  source: string
  target: string
  predicate: string
  sources?: string[]
  subject_qualifier?: string
  object_qualifier?: string
  strength?: number
  disputed?: boolean
  prevails?: boolean
}

/** Study parameters of a source (never graph nodes). Values come with quotes from the text. */
export type StudyProfile = {
  design: string
  sample_size: number | null
  control_size: number | null
  species: string | null
  population: string | null
  randomized: boolean | null
  blinding: 'none' | 'single' | 'double' | null
  controlled: boolean | null
  duration: string | null
  year: number | null
  cell_line: string | null
  replicates: number | null
  dose: string | null
  extras: { name: string; value: string; quote: string }[]
  [quote: `${string}_quote`]: string | null
}
export type Source = {
  name: string
  profile: StudyProfile | null
  score: number
  breakdown: string[]
  rejected: { field: string; value: unknown; reason: string }[]
}
export type GraphJSON = { nodes: GraphNode[]; links: GraphLink[] }

export type ModelOption = { id: string; label: string; provider: string; model: string; efforts: string[] }
export type Config = {
  default_model: string
  models: ModelOption[]
  efforts: string[]
  extractors: string[]
  sinks: string[]
}
export type ExtractResponse = { extraction: Extraction; graph: GraphJSON; sources: Source[] }

const BASE = import.meta.env.VITE_API_URL ?? ''

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    ...init,
    headers: { 'Content-Type': 'application/json', ...init?.headers },
  })
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`
    try {
      const body = await res.json()
      detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail)
    } catch {
      /* non-JSON error body */
    }
    throw new Error(detail)
  }
  return res.json() as Promise<T>
}

export const getConfig = () => request<Config>('/api/config')

export type Evidence = { source: string; sentence: string }
export type Hop = {
  subject: string
  predicate: string
  object: string
  subject_qualifier: string | null
  object_qualifier: string | null
  sign: number | null
  reversed: boolean
  direction: 'forward' | 'backward' | 'either'
  sources: string[]
  evidence: Evidence[]
  strength: number | null
  disputed: boolean
  prevails: boolean | null
}
export type PathNode = { name: string; type: string; id: string | null }
export type DiscoveredPath = {
  nodes: PathNode[]
  hops: Hop[]
  sources: string[]
  effect: 'increase' | 'decrease' | null
  effect_label: string | null
  strength: number | null
  disputed: boolean
  contradicted: boolean
  /** chain a→b→c; shared_target a→b←c; common_cause a←b→c; mixed. */
  shape: 'chain' | 'shared_target' | 'common_cause' | 'mixed'
}
/** A relation by display names, as the graph draws it. */
export type EdgeRef = {
  subject: string
  predicate: string
  object: string
  subject_qualifier: string | null
  object_qualifier: string | null
  sources: string[]
  disputed: boolean
  prevails: boolean | null
}
/** A group of entities: a cluster or one side of a bottleneck. */
export type Area = { nodes: string[]; sources: string[]; cluster: number | null }
export type Bottleneck = { areas: [Area, Area]; links: EdgeRef[]; sources: string[]; bridge: boolean }
export type Connector = { node: string; type: string; betweenness: number; degree: number; clusters: number; sources: string[] }
export type Dispute = { subject: string; object: string; edges: EdgeRef[] }
export type Insights = {
  clusters: Area[]
  bottlenecks: Bottleneck[]
  islands: Area[]
  connectors: Connector[]
  consensus: EdgeRef[]
  single_source: number
  disputes: Dispute[]
}

export type DiscoverResponse = {
  graph: GraphJSON
  sources: string[]
  profiles: Source[]
  paths: DiscoveredPath[]
  insights?: Insights | null
}
export type DiscoverOptions = { maxHops: number }

export const discover = (
  sources: { name: string; text: string }[],
  pipeline: PipelineConfig,
  options: DiscoverOptions,
  signal?: AbortSignal,
) =>
  request<DiscoverResponse>('/api/discover', {
    method: 'POST',
    body: JSON.stringify({ sources, pipeline, max_hops: options.maxHops }), // every path shape (undirected)
    signal,
  })

// -- pipeline editor ---------------------------------------------------

/** A block spec, as in the YAML configs: {"name": "paragraphs", "max_chars": 4000}. */
export type Spec = { name: string; [option: string]: unknown }
export type PipelineConfig = { profiler?: Spec; chunker?: Spec; entities?: Spec; extractor?: Spec; linker?: Spec; ontologies?: Spec[] }

export type ParamInfo = {
  name: string
  kind: 'bool' | 'int' | 'float' | 'str' | 'choice' | 'list' | 'block' | 'blocks' | 'other'
  required: boolean
  default: unknown
  nullable: boolean
  choices: unknown[] | null
  stage: string | null
  description: string
}
export type BlockInfo = {
  stage: string
  name: string
  summary: string
  params: ParamInfo[]
  requires: string[]
  extra: string | null
  available: boolean
  ontologies: boolean
}
export type Idea = { stage: string; name: string; summary: string; why: string }
export type Catalog = {
  stages: { stage: string; description: string }[]
  blocks: BlockInfo[]
  ideas: Idea[]
  default_pipeline: PipelineConfig
  models: ModelOption[]
}
export type Problem = { path: string; message: string }
export type CheckResult = { errors: Problem[]; yaml: string }

export const getCatalog = () => request<Catalog>('/api/pipeline/catalog')

export const checkPipeline = (pipeline: PipelineConfig, signal?: AbortSignal) =>
  request<CheckResult>('/api/pipeline/check', { method: 'POST', body: JSON.stringify({ pipeline }), signal })

export const extract = (text: string, pipeline: PipelineConfig, signal?: AbortSignal) =>
  request<ExtractResponse>('/api/extract', {
    method: 'POST',
    body: JSON.stringify({ text, pipeline }),
    signal,
  })
