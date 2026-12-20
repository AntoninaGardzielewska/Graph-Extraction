import type { Area, EdgeRef, Insights } from './api'
import { clusterColor, edgeKey, linkLabel, typeColor } from './graph'

/** What to light up in the graph for a picked insight. */
export type InsightPick = { key: string; nodes: string[]; links: EdgeRef[]; areas?: boolean }

const plural = (n: number, word: string, many = `${word}s`) => `${n} ${n === 1 ? word : many}`

function areaLabel(a: Area) {
  const head = a.nodes.slice(0, 3).join(', ')
  return a.nodes.length > 3 ? `${head} +${a.nodes.length - 3}` : head
}

function Edge({ e }: { e: EdgeRef }) {
  return (
    <span className="insight-edge">
      {e.subject} <code>{linkLabel(e)}</code> {e.object}
      <span className={`count ${e.sources.length > 1 ? 'many' : ''}`} title={e.sources.join(', ')}>
        {e.sources.length}
      </span>
    </span>
  )
}

type Props = {
  insights: Insights
  picked: string | null
  onPick: (pick: InsightPick | null) => void
  byCluster: boolean
  onByCluster: (on: boolean) => void
}

export default function InsightsPanel({ insights, picked, onPick, byCluster, onByCluster }: Props) {
  const toggle = (pick: InsightPick) => onPick(picked === pick.key ? null : pick)
  const item = (key: string) => `insight ${picked === key ? 'picked' : ''}`
  const { clusters, bottlenecks, islands, connectors, consensus, disputes } = insights

  return (
    <div className="insights">
      <section>
        <h3>
          Knowledge clusters <span className="muted">· {clusters.length}</span>
          <label className="toggle">
            <input type="checkbox" checked={byCluster} onChange={(e) => onByCluster(e.target.checked)} /> colour nodes by cluster
          </label>
        </h3>
        <p className="muted small">Groups of entities the sources relate densely to each other.</p>
        {clusters.map((c, i) => (
          <button key={i} className={item(`c${i}`)} onClick={() => toggle({ key: `c${i}`, nodes: c.nodes, links: [], areas: true })}>
            <i className="dot" style={{ background: clusterColor(i) }} />
            <span className="grow">
              {areaLabel(c)} <span className="muted">· {plural(c.nodes.length, 'entity', 'entities')}, {plural(c.sources.length, 'source')}</span>
            </span>
          </button>
        ))}
      </section>

      <section>
        <h3>Bottlenecks <span className="muted">· {bottlenecks.length}</span></h3>
        <p className="muted small">
          Two areas joined by a single relation (or very few): the sources say little about how they connect. A
          place to look for missing knowledge, especially when one source alone states the link.
        </p>
        {bottlenecks.length === 0 && <p className="muted small">None: every pair of areas is joined by several relations.</p>}
        {bottlenecks.map((b, i) => (
          <button
            key={i}
            className={item(`b${i}`)}
            onClick={() => toggle({ key: `b${i}`, nodes: [...b.areas[0].nodes, ...b.areas[1].nodes], links: b.links, areas: true })}
          >
            <span className="areas">
              <b>{areaLabel(b.areas[0])}</b> ⟷ <b>{areaLabel(b.areas[1])}</b>
            </span>
            <span className="muted small">only via</span>
            {b.links.map((e) => <Edge key={edgeKey(e)} e={e} />)}
            <span className="path-meta">
              {b.bridge && <span className="badge" title="Removing this relation splits the graph in two">the only route</span>}
              {b.sources.length === 1 && <span className="badge warn" title={`Stated only by ${b.sources[0]}`}>one source</span>}
            </span>
          </button>
        ))}
      </section>

      {islands.length > 0 && (
        <section>
          <h3>Unconnected areas <span className="muted">· {islands.length}</span></h3>
          <p className="muted small">No relation links these to the rest of the graph.</p>
          {islands.map((a, i) => (
            <button key={i} className={item(`i${i}`)} onClick={() => toggle({ key: `i${i}`, nodes: a.nodes, links: [], areas: true })}>
              {areaLabel(a)} <span className="muted">· {a.sources.join(', ')}</span>
            </button>
          ))}
        </section>
      )}

      {connectors.length > 0 && (
        <section>
          <h3>Key connectors</h3>
          <p className="muted small">Entities on many of the shortest routes between others: what ties the areas together.</p>
          {connectors.map((c) => (
            <button key={c.node} className={item(`n${c.node}`)} onClick={() => toggle({ key: `n${c.node}`, nodes: [c.node], links: [] })}>
              <i className="dot" style={{ background: typeColor(c.type) }} />
              <span className="grow">
                {c.node}{' '}
                <span className="muted">
                  · touches {plural(c.clusters, 'cluster')} · {plural(c.degree, 'relation')}
                </span>
              </span>
              <span className="bar" style={{ width: `${Math.round(c.betweenness * 100)}%` }} title={`betweenness ${c.betweenness.toFixed(2)}`} />
            </button>
          ))}
        </section>
      )}

      <section>
        <h3>Best-supported relations</h3>
        <p className="muted small">
          Stated by several sources. {plural(insights.single_source, 'relation')} rest
          {insights.single_source === 1 ? 's' : ''} on a single source.
        </p>
        {consensus.length === 0 && <p className="muted small">No relation is stated by more than one source.</p>}
        {consensus.map((e) => (
          <button key={edgeKey(e)} className={item(`e${edgeKey(e)}`)} onClick={() => toggle({ key: `e${edgeKey(e)}`, nodes: [e.subject, e.object], links: [e] })}>
            <Edge e={e} />
          </button>
        ))}
      </section>

      {disputes.length > 0 && (
        <section>
          <h3>Disputes <span className="muted">· {disputes.length}</span></h3>
          <p className="muted small">Sources relate these with opposite effects; both claims stay in the graph.</p>
          {disputes.map((d, i) => (
            <button key={i} className={item(`d${i}`)} onClick={() => toggle({ key: `d${i}`, nodes: [d.subject, d.object], links: d.edges })}>
              {d.edges.map((e) => (
                <span key={edgeKey(e)} className={e.prevails === false ? 'weaker' : ''}>
                  <Edge e={e} />
                </span>
              ))}
            </button>
          ))}
        </section>
      )}
    </div>
  )
}
