import type { Catalog, CheckResult, PipelineConfig } from './api'
import { describePipeline } from './pipeline'

type Props = {
  pipeline: PipelineConfig | null
  catalog: Catalog | null
  check: CheckResult | null
  onEdit: () => void
}

/** The pipeline the Extract and Discover pages run, with a link to edit it. */
export default function PipelineSummary({ pipeline, catalog, check, onEdit }: Props) {
  const errors = check?.errors.length ?? 0
  return (
    <div className={`pipeline-summary ${errors ? 'invalid' : ''}`}>
      <div className="row">
        <span className="field-label">Pipeline</span>
        <button className="link" onClick={onEdit}>Edit pipeline →</button>
      </div>
      {pipeline ? (
        <ul>
          {describePipeline(pipeline, catalog).map((line) => <li key={line}>{line}</li>)}
        </ul>
      ) : (
        <span className="muted">Loading…</span>
      )}
      {errors > 0 && (
        <span className="field-error">
          {errors} problem{errors > 1 ? 's' : ''}: fix {errors > 1 ? 'them' : 'it'} in the Pipeline tab before running.
        </span>
      )}
    </div>
  )
}
