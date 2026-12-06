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
}
export type GraphJSON = { nodes: GraphNode[]; links: GraphLink[] }

export type ModelOption = { id: string; label: string; provider: string; efforts: string[] }
export type Config = {
  default_model: string
  models: ModelOption[]
  efforts: string[]
  extractors: string[]
  sinks: string[]
}
export type ExtractResponse = { extraction: Extraction; graph: GraphJSON }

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
  sources: string[]
  evidence: Evidence[]
}
export type PathNode = { name: string; type: string; id: string | null }
export type DiscoveredPath = {
  nodes: PathNode[]
  hops: Hop[]
  sources: string[]
  effect: 'increase' | 'decrease' | null
  effect_label: string | null
}
export type DiscoverResponse = { graph: GraphJSON; sources: string[]; paths: DiscoveredPath[] }
export type DiscoverOptions = { maxHops: number; undirected: boolean }

export const discover = (
  sources: { name: string; text: string }[],
  model: string,
  effort: string | null,
  options: DiscoverOptions,
  signal?: AbortSignal,
) =>
  request<DiscoverResponse>('/api/discover', {
    method: 'POST',
    body: JSON.stringify({ sources, model, effort, max_hops: options.maxHops, undirected: options.undirected }),
    signal,
  })

export const extract = (text: string, model: string, effort: string | null, signal?: AbortSignal) =>
  request<ExtractResponse>('/api/extract', {
    method: 'POST',
    body: JSON.stringify({ text, model, effort }),
    signal,
  })
