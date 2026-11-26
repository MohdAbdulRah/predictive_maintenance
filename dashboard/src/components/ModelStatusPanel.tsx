import type { ModelStatusResponse } from '../api'

interface Props {
    data: ModelStatusResponse | null
    loading: boolean
    error: boolean
}

const stageLabels: Record<string, string> = {
    anomaly: 'Stage A — Anomaly',
    failure: 'Stage B — Failure',
    rul: 'Stage C — RUL',
}

const statusColor: Record<string, string> = {
    not_trained: 'var(--clr-muted)',
    insufficient_data: 'var(--clr-warning)',
    prediction_available: 'var(--clr-success)',
    trained: 'var(--clr-success)',
    model_unavailable: 'var(--clr-danger)',
    ok: 'var(--clr-success)',
}

export default function ModelStatusPanel({ data, loading, error }: Props) {
    const ai4iModels = data?.ai4i_models ?? []

    return (
        <div className="panel col-12">
            <div className="panel-header">
                <span className="panel-title">
                    <span>⚙️</span> Model Registry &amp; Training Gates
                </span>
            </div>

            {loading && (
                <div className="model-stages">
                    {['anomaly', 'failure', 'rul'].map(s => (
                        <div className="model-stage-card" key={s}>
                            <div className="skeleton" style={{ width: '60%' }} />
                            <div className="skeleton" style={{ width: '40%', marginTop: 8 }} />
                        </div>
                    ))}
                </div>
            )}

            {error && !loading && (
                <div className="state-message">
                    <span className="state-message-icon">⚠️</span>
                    <span className="state-message-title">Could not load model status</span>
                </div>
            )}

            {data && !loading && (
                <>
                    <div className="model-stages">
                        {Object.entries(data.stages).map(([key, stage]) => {
                            const trainedAt = stage.trained_at ?? stage.registry?.trained_at
                            return (
                                <div className="model-stage-card" key={key}>
                                    <span className="model-stage-name">{stageLabels[key] ?? key}</span>
                                    <span
                                        className="model-stage-status"
                                        style={{ color: statusColor[stage.status] ?? 'var(--clr-text-dim)' }}
                                    >
                                        {stage.status.replace(/_/g, ' ')}
                                    </span>
                                    <span className="model-stage-detail">
                                        artifact: {stage.artifact_present ? '✓ present' : '✗ missing'}
                                    </span>
                                    {trainedAt && (
                                        <span className="model-stage-detail">
                                            trained: {new Date(trainedAt).toLocaleString()}
                                        </span>
                                    )}
                                    {!stage.artifact_present && key === 'anomaly' && (
                                        <span className="model-stage-detail" style={{ color: 'var(--clr-warning)', marginTop: 4, fontSize: '0.68rem' }}>
                                            Run: python -m training.train_anomaly
                                        </span>
                                    )}
                                </div>
                            )
                        })}
                    </div>

                    {ai4iModels.length > 0 && (
                        <>
                            <div className="divider" />
                            <div style={{ fontSize: '0.72rem', color: 'var(--clr-text-label)', fontWeight: 600, letterSpacing: '0.06em', textTransform: 'uppercase', marginBottom: 'var(--space-3)' }}>
                                AI4I Classification Models ({ai4iModels.filter(m => m.artifact_present).length}/{ai4iModels.length} active)
                            </div>
                            <div className="model-stages">
                                {ai4iModels.map(m => (
                                    <div className="model-stage-card" key={m.name}>
                                        <span className="model-stage-name">
                                            {m.name}{m.is_best ? ' ⭐' : ''}
                                        </span>
                                        <span
                                            className="model-stage-status"
                                            style={{ color: m.artifact_present ? 'var(--clr-success)' : 'var(--clr-muted)' }}
                                        >
                                            {m.artifact_present ? 'trained' : 'missing'}
                                        </span>
                                        <span className="model-stage-detail">
                                            artifact: {m.artifact_present ? `✓ ${m.artifact}` : '✗ missing'}
                                        </span>
                                        <span className="model-stage-detail">
                                            ROC-AUC: {(m.roc_auc * 100).toFixed(1)}% · Acc: {(m.accuracy * 100).toFixed(1)}%
                                        </span>
                                    </div>
                                ))}
                            </div>
                        </>
                    )}
                </>
            )}
        </div>
    )
}
