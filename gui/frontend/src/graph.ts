import type { LinkObject, NodeObject } from 'react-force-graph-2d'
import type { EdgeRef, GraphJSON } from './api'

export type Node = NodeObject<{ id: string; type: string; sources?: string[] }>
export type Link = LinkObject<
  Node,
  {
    predicate: string
    sources?: string[]
    subject_qualifier?: string | null
    object_qualifier?: string | null
    strength?: number
    disputed?: boolean
    prevails?: boolean
  }
>
export type Graph = { nodes: Node[]; links: Link[] }

/** force-graph replaces link endpoints with node objects once it runs. */
export const endId = (end: Link['source']): string =>
  typeof end === 'object' && end !== null ? String(end.id) : String(end)

export const linkKey = (l: Link) =>
  `${endId(l.source)}|${l.predicate}|${endId(l.target)}|${l.subject_qualifier ?? ''}|${l.object_qualifier ?? ''}`

/** ↑ / ↓ for INCREASED / DECREASED; other qualifiers in lower case. */
export const qualifierMark = (q?: string | null) =>
  !q ? '' : q === 'INCREASED' ? '↑' : q === 'DECREASED' ? '↓' : q.toLowerCase()

/** Predicate with qualifiers: "↑WORSENS" = a high subject worsens the object. */
export const linkLabel = (l: { predicate: string; subject_qualifier?: string | null; object_qualifier?: string | null }) =>
  `${qualifierMark(l.subject_qualifier)}${l.predicate}${qualifierMark(l.object_qualifier)}`

/**
 * Merge an incoming graph into the current one. Existing node objects are
 * kept (so their positions and pins survive); new nodes spawn near the
 * centre of mass of the graph.
 */
export function mergeGraph(current: Graph, incoming: GraphJSON): Graph {
  const nodes = new Map(current.nodes.map((n) => [n.id, n]))
  for (const n of incoming.nodes) {
    const existing = nodes.get(n.id)
    if (!existing) nodes.set(n.id, { ...n })
    else if (existing.type === 'UNKNOWN' && n.type !== 'UNKNOWN') existing.type = n.type
  }
  const links = new Map(current.links.map((l) => [linkKey(l), l]))
  for (const l of incoming.links) {
    const link: Link = { ...l }
    if (!links.has(linkKey(link))) links.set(linkKey(link), link)
  }
  return { nodes: [...nodes.values()], links: [...links.values()] }
}

export const fromJSON = (g: GraphJSON): Graph => mergeGraph({ nodes: [], links: [] }, g)

/** Stable, readable colour per entity type. */
const PALETTE = [
  '#3b82f6', '#ec4899', '#10b981', '#f59e0b', '#8b5cf6',
  '#ef4444', '#06b6d4', '#65a30d', '#f97316', '#d946ef',
]
const assigned = new Map<string, string>()
export function typeColor(type: string): string {
  if (type === 'UNKNOWN') return '#94a3b8'
  let c = assigned.get(type)
  if (!c) {
    c = PALETTE[assigned.size % PALETTE.length]
    assigned.set(type, c)
  }
  return c
}

/** Colour per source document, distinct from the entity-type palette. */
const SOURCE_PALETTE = ['#2563eb', '#db2777', '#059669', '#d97706', '#7c3aed', '#dc2626', '#0891b2', '#4d7c0f', '#ea580c', '#c026d3']
export const sourceColor = (sources: string[], name: string): string =>
  SOURCE_PALETTE[Math.max(0, sources.indexOf(name)) % SOURCE_PALETTE.length]

/** Curve parallel links between the same pair so their labels don't overlap. */
export function assignCurvature(g: Graph): Graph {
  const groups = new Map<string, Link[]>()
  for (const l of g.links) {
    const [a, b] = [endId(l.source), endId(l.target)].sort()
    const k = `${a}|${b}`
    if (!groups.has(k)) groups.set(k, [])
    groups.get(k)!.push(l)
  }
  for (const links of groups.values()) {
    if (links.length === 1) {
      links[0].curvature = 0
      continue
    }
    links.forEach((l, i) => {
      // Spread around 0; flip sign for links stored in the reverse direction
      // so opposite-direction links don't trace the same arc.
      const c = (i - (links.length - 1) / 2) * 0.35
      l.curvature = endId(l.source) < endId(l.target) ? c : -c
    })
  }
  return g
}

/** Key of a relation from the backend's insights, as ``linkKey`` of its link. */
export const edgeKey = (e: EdgeRef) =>
  `${e.subject}|${e.predicate}|${e.object}|${e.subject_qualifier ?? ''}|${e.object_qualifier ?? ''}`

/** Colour per knowledge cluster. */
const CLUSTER_PALETTE = ['#2563eb', '#16a34a', '#ea580c', '#9333ea', '#0891b2', '#db2777', '#ca8a04', '#4f46e5', '#059669', '#dc2626']
export const clusterColor = (i: number) => CLUSTER_PALETTE[i % CLUSTER_PALETTE.length]
