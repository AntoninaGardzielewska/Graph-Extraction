import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import ForceGraph2D, { type ForceGraphMethods } from 'react-force-graph-2d'
import { endId, linkKey, linkLabel, typeColor, type Graph, type Link, type Node } from './graph'

type Props = {
  graph: Graph
  selected: string | null
  onSelect: (id: string | null) => void
  search: string
  showLinkLabels: boolean
  linkDistance: number
  repulsion: number
  fitSignal: number
  /** Show only these nodes and links at full strength (e.g. a selected path). */
  highlight?: { nodes: Set<string>; links: Set<string> } | null
  /** Colour of an active link (default: slate). */
  linkColorOf?: (l: Link) => string
  /** Colour of a node (default: by entity type). */
  nodeColorOf?: (n: Node) => string
  emptyMessage?: ReactNode
}

const BG = '#f8fafc'

export default function GraphView({
  graph, selected, onSelect, search, showLinkLabels, linkDistance, repulsion, fitSignal,
  highlight, linkColorOf, nodeColorOf, emptyMessage,
}: Props) {
  const fgRef = useRef<ForceGraphMethods<Node, Link> | undefined>(undefined)
  const boxRef = useRef<HTMLDivElement>(null)
  const [size, setSize] = useState({ width: 800, height: 600 })
  const [hover, setHover] = useState<string | null>(null)

  // Fill the container.
  useEffect(() => {
    const el = boxRef.current
    if (!el) return
    const ro = new ResizeObserver(([e]) =>
      setSize({ width: e.contentRect.width, height: e.contentRect.height }),
    )
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  // Physics knobs.
  useEffect(() => {
    const fg = fgRef.current
    if (!fg) return
    fg.d3Force('link')?.distance(linkDistance)
    fg.d3Force('charge')?.strength(-repulsion)
    fg.d3ReheatSimulation()
  }, [linkDistance, repulsion, graph])

  useEffect(() => {
    if (fitSignal) fgRef.current?.zoomToFit(600, 60)
  }, [fitSignal])

  // Degree (for node size) and neighbourhood (for highlighting).
  const { degree, neighbours } = useMemo(() => {
    const degree = new Map<string, number>()
    const neighbours = new Map<string, Set<string>>()
    for (const l of graph.links) {
      const s = endId(l.source), t = endId(l.target)
      degree.set(s, (degree.get(s) ?? 0) + 1)
      degree.set(t, (degree.get(t) ?? 0) + 1)
      if (!neighbours.has(s)) neighbours.set(s, new Set())
      if (!neighbours.has(t)) neighbours.set(t, new Set())
      neighbours.get(s)!.add(t)
      neighbours.get(t)!.add(s)
    }
    return { degree, neighbours }
  }, [graph])

  const focus = hover ?? selected
  const q = search.trim().toLowerCase()

  const isActive = useCallback(
    (id: string) => {
      if (highlight) return highlight.nodes.has(id)
      if (q && !id.toLowerCase().includes(q)) return false
      if (!focus) return true
      return id === focus || !!neighbours.get(focus)?.has(id)
    },
    [focus, neighbours, q, highlight],
  )
  const linkActive = useCallback(
    (l: Link) => {
      if (highlight) return highlight.links.has(linkKey(l))
      const s = endId(l.source), t = endId(l.target)
      if (q && !(s.toLowerCase().includes(q) || t.toLowerCase().includes(q))) return false
      return !focus || s === focus || t === focus
    },
    [focus, q, highlight],
  )

  // Thicker for stronger evidence (summed source scores), on a log scale.
  const baseWidth = (l: Link) => (l.strength === undefined ? 1 : Math.min(1 + Math.log2(1 + l.strength) * 0.8, 6))

  const radius = useCallback((n: Node) => 5 + Math.sqrt(degree.get(n.id) ?? 0) * 2.5, [degree])

  const drawNode = useCallback(
    (n: Node, ctx: CanvasRenderingContext2D, scale: number) => {
      const r = radius(n)
      const active = isActive(n.id)
      ctx.globalAlpha = active ? 1 : 0.15
      ctx.beginPath()
      ctx.arc(n.x!, n.y!, r, 0, 2 * Math.PI)
      ctx.fillStyle = nodeColorOf ? nodeColorOf(n) : typeColor(n.type)
      ctx.fill()
      if (n.id === selected || n.fx !== undefined) {
        ctx.lineWidth = (n.id === selected ? 3 : 1.5) / scale
        ctx.strokeStyle = n.id === selected ? '#0f172a' : '#64748b'
        ctx.setLineDash(n.id === selected ? [] : [3 / scale, 2 / scale])
        ctx.stroke()
        ctx.setLineDash([])
      }
      const fontSize = Math.max(11 / scale, 2.5)
      ctx.font = `${n.id === focus ? 600 : 400} ${fontSize}px Inter, system-ui, sans-serif`
      ctx.textAlign = 'center'
      ctx.textBaseline = 'top'
      ctx.fillStyle = '#1e293b'
      ctx.fillText(n.id, n.x!, n.y! + r + 2 / scale)
      ctx.globalAlpha = 1
    },
    [isActive, selected, focus, radius, nodeColorOf],
  )

  const paintPointer = useCallback(
    (n: Node, color: string, ctx: CanvasRenderingContext2D) => {
      ctx.fillStyle = color
      ctx.beginPath()
      ctx.arc(n.x!, n.y!, radius(n) + 2, 0, 2 * Math.PI)
      ctx.fill()
    },
    [radius],
  )

  // On every edge: how many sources state it, in a small disc (dark from 2
  // up), after the predicate when labels are shown.
  const drawLinkLabel = useCallback(
    (l: Link, ctx: CanvasRenderingContext2D, scale: number) => {
      if (!linkActive(l)) return
      const withLabel = showLinkLabels || !!focus
      const count = l.sources?.length ?? 0
      if (!withLabel && !count) return
      const s = l.source as Node, t = l.target as Node
      if (s.x === undefined || t.x === undefined) return
      // Midpoint of the drawn edge: on a curved (quadratic Bézier) link that's
      // ¼·start + ½·control + ¼·end; force-graph stores the control point.
      const cp = l.__controlPoints as [number, number] | undefined
      const x = cp ? 0.25 * s.x + 0.5 * cp[0] + 0.25 * t.x! : (s.x + t.x!) / 2
      const y = cp ? 0.25 * s.y! + 0.5 * cp[1] + 0.25 * t.y! : (s.y! + t.y!) / 2
      const fontSize = Math.max(9 / scale, 2)
      ctx.font = `${fontSize}px Inter, system-ui, sans-serif`
      ctx.textAlign = 'center'
      ctx.textBaseline = 'middle'
      const r = fontSize * 0.72
      let cx = x
      if (withLabel) {
        const label = linkLabel(l)
        const w = ctx.measureText(label).width
        const shift = count ? r + 1 / scale : 0 // room for the disc on the right
        ctx.fillStyle = 'rgba(255,255,255,0.9)'
        ctx.fillRect(x - shift - w / 2 - 2 / scale, y - fontSize / 2 - 1 / scale, w + 4 / scale, fontSize + 2 / scale)
        ctx.fillStyle = '#b45309'
        ctx.fillText(label, x - shift, y)
        cx = x - shift + w / 2 + 2 / scale + r
      }
      if (count) {
        ctx.beginPath()
        ctx.arc(cx, y, r, 0, 2 * Math.PI)
        ctx.fillStyle = count > 1 ? '#0f172a' : '#94a3b8'
        ctx.fill()
        ctx.fillStyle = '#fff'
        ctx.font = `600 ${fontSize * 0.85}px Inter, system-ui, sans-serif`
        ctx.fillText(String(count), cx, y + fontSize * 0.04)
      }
    },
    [showLinkLabels, focus, linkActive],
  )

  return (
    <div ref={boxRef} className="graph-box">
      {graph.nodes.length === 0 ? (
        <div className="empty">
          {emptyMessage ?? <p>Write some text and press <b>▶ Extract</b>.</p>}
          <p className="muted">Drag nodes to pin them · right-click to unpin · scroll to zoom</p>
        </div>
      ) : (
        <ForceGraph2D<Node, Link>
          ref={fgRef}
          graphData={graph}
          width={size.width}
          height={size.height}
          backgroundColor={BG}
          nodeId="id"
          nodeLabel={(n) => `${n.id} (${n.type})`}
          nodeCanvasObject={drawNode}
          nodePointerAreaPaint={paintPointer}
          linkColor={(l) =>
            !linkActive(l)
              ? 'rgba(100,116,139,0.08)'
              : l.disputed && l.prevails === false
                ? '#dc2626' // the weaker side of a dispute
                : linkColorOf
                  ? linkColorOf(l)
                  : 'rgba(100,116,139,0.6)'
          }
          linkWidth={(l) => baseWidth(l) + (highlight && linkActive(l) ? 2 : focus && linkActive(l) ? 1 : 0)}
          linkLineDash={(l) => (l.disputed ? [5, 3] : null)}
          linkCurvature={(l) => (l.curvature as number | undefined) ?? 0}
          linkDirectionalArrowLength={5}
          linkDirectionalArrowRelPos={0.92}
          linkLabel={(l) => {
            const q = (v?: string | null) => (v ? ` (${v.toLowerCase()})` : '')
            const lines = [`${endId(l.source)}${q(l.subject_qualifier)} —${l.predicate}→ ${endId(l.target)}${q(l.object_qualifier)}`]
            if (l.sources?.length)
              lines.push(`stated by ${l.sources.length} source${l.sources.length === 1 ? '' : 's'}: ${l.sources.join(', ')}`)
            if (l.strength !== undefined) lines.push(`strength ${l.strength.toFixed(1)}`)
            if (l.disputed)
              lines.push(l.prevails === true ? 'disputed: stronger side' : l.prevails === false ? 'disputed: weaker side' : 'disputed: a draw')
            return lines.join('<br>')
          }}
          linkCanvasObjectMode={() => 'after'}
          linkCanvasObject={drawLinkLabel}
          onNodeHover={(n) => setHover(n ? n.id : null)}
          onNodeClick={(n) => onSelect(n.id === selected ? null : n.id)}
          onNodeRightClick={(n) => {
            n.fx = undefined
            n.fy = undefined
            fgRef.current?.d3ReheatSimulation()
          }}
          onNodeDragEnd={(n) => {
            n.fx = n.x
            n.fy = n.y
          }}
          onBackgroundClick={() => onSelect(null)}
          cooldownTicks={200}
        />
      )}
    </div>
  )
}
