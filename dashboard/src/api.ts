/* Typed API helpers for the PM dashboard */

const API = (import.meta as any).env?.VITE_API ?? ''

async function get<T>(path: string): Promise<T> {
    const res = await fetch(`${API}${path}`)
    if (!res.ok) throw new Error(`HTTP ${res.status}`)
    return res.json() as Promise<T>
}

// ---------- Types ----------

export type ApiStatus =
    | 'ok'
    | 'no_data'
    | 'not_trained'
    | 'insufficient_data'
    | 'prediction_available'
    | 'model_unavailable'

export interface Observation {
    data_item_id: string
    name: string
    type: string
    category: string
    value: number | string | null
    unavailable: boolean
    units: string | null
    timestamp: string
    condition_level: string | null
    component_path: string
}

export interface LiveResponse {
    status: ApiStatus
    machine_id: string | null
    observations: Observation[]
    generated_at: string
}

export interface AnomalyResult {
    timestamp: string
    operating_state: string
    anomaly_score: number | null
    status: string
    reason: string | null
    top_features: { feature: string; z?: number; robust_z?: number; value?: number; training_median?: number }[]
}

export interface AnomalyResponse {
    machine_id: string | null
    status: ApiStatus
    kind?: string
    disclaimer?: string | null
    results?: AnomalyResult[]
    message?: string
    generated_at: string
}

export interface FailureRiskResponse {
    machine_id: string | null
    status: ApiStatus
    horizons_hours?: number[]
    probabilities: Record<string, number> | null
    message?: string
    generated_at: string
}

export interface RULResponse {
    machine_id: string | null
    status: ApiStatus
    rul_hours: number | null
    rul_p10_h?: number | null
    rul_p90_h?: number | null
    operating_age_h?: number | null
    p_fail_within_h?: Record<string, number>
    backend?: string | null
    trained_at?: string | null
    note?: string | null
    message?: string
    generated_at: string
}

export interface Recommendation {
    signal_type: string
    urgency?: string
    recommended_urgency?: string
    risk_level: string
    detected_issue: string
    suggested_inspection: string[]
    confidence: string
    limitations: string
}

export interface RecommendationsResponse {
    machine_id: string | null
    status: ApiStatus
    recommendations: Recommendation[]
    note?: string
    message?: string
    generated_at: string
}

export interface StageStatus {
    status: string
    artifact_present: boolean
    trained_at: string | null
    detail?: Record<string, unknown> | null
    registry?: {
        status?: string
        trained_at?: string | null
        artifact_path?: string | null
        detail?: Record<string, unknown> | null
    } | null
}

export interface AI4IModelStatus {
    name: string
    artifact: string
    artifact_present: boolean
    is_best: boolean
    roc_auc: number
    accuracy: number
    threshold: number | null
}

export interface ModelStatusResponse {
    stages: Record<string, StageStatus>
    ai4i_models?: AI4IModelStatus[]
    generated_at: string
}

// ---------- Visuals Types ----------

export interface VisualsOverview {
    machine_id: string
    total_observations: number
    active_sensors: number
    best_model: string
    roc_auc: number
    accuracy_pct: number
    rul_hours: number | null
    total_models_trained: number
}

export interface ModelBenchmarkItem {
    name: string
    roc_auc: number
    accuracy: number
    f1_score: number
    avg_precision: number
    precision: number
    recall: number
    threshold: number
    is_best: boolean
}

export interface FeatureImportance {
    feature: string
    importance: number
    category: string
}

export interface ModelBenchmarksResponse {
    models: ModelBenchmarkItem[]
    best_model_name: string
    best_model_threshold: number
    test_metrics: Record<string, number>
    feature_importances: FeatureImportance[]
}

export interface TelemetryPoint {
    timestamp: string
    time: string
    z_load: number | null
    x_load: number | null
    feedrate: number | null
    spindle_speed: number | null
    spindle_load: number | null
}

export interface SensorMeta {
    id: string
    key: keyof TelemetryPoint
    name: string
    unit: string
    color: string
    min: number
    max: number
}

export interface TelemetrySeriesResponse {
    series: TelemetryPoint[]
    sensors: SensorMeta[]
}

export interface FailureModeItem {
    mode: string
    key: string
    count: number
    color: string
    description: string
}

export interface MachineTypeBreakdown {
    type: string
    label: string
    total: number
    failures: number
    normal: number
    failure_rate: number
}

export interface SensorComparisonItem {
    parameter: string
    normal: number
    failed: number
    unit: string
}

export interface FailureModesResponse {
    total_machines: number
    total_failures: number
    failure_rate_pct: number
    failure_modes: FailureModeItem[]
    type_breakdown: MachineTypeBreakdown[]
    sensor_comparison: SensorComparisonItem[]
}

export interface ScatterPoint {
    speed: number
    torque: number
    tool_wear: number
    failed: 0 | 1
    status: 'Failure' | 'Normal'
    type: string
    air_temp: number
    proc_temp: number
}

export interface ScatterSampleResponse {
    points: ScatterPoint[]
}

export interface SurvivalPoint {
    hours: number
    survival_prob: number
    failure_prob: number
    hazard_rate: number
}

export interface HorizonItem {
    horizon: string
    hours: number
    probability: number
    risk_level: string
    color: string
}

export interface SurvivalCurveResponse {
    current_rul_hours: number | null
    operating_age_hours: number
    curve: SurvivalPoint[]
    horizons: HorizonItem[]
    distribution: string
    shape_parameter: number
    scale_parameter: number
}

// ---------- Fetchers ----------

export const fetchLive = () => get<LiveResponse>('/api/machine/live')
export const fetchAnomalies = () => get<AnomalyResponse>('/api/predictions/anomalies')
export const fetchFailureRisk = () => get<FailureRiskResponse>('/api/predictions/failure-risk')
export const fetchRUL = () => get<RULResponse>('/api/predictions/rul')
export const fetchRecommendations = () => get<RecommendationsResponse>('/api/maintenance/recommendations')
export const fetchModelStatus = () => get<ModelStatusResponse>('/api/model/status')
export const fetchHealth = () => get<{ ok: boolean }>('/health')

// Visuals fetchers
export const fetchVisualsOverview = () => get<VisualsOverview>('/api/visuals/overview')
export const fetchModelBenchmarks = () => get<ModelBenchmarksResponse>('/api/visuals/model-benchmarks')
export const fetchTelemetrySeries = () => get<TelemetrySeriesResponse>('/api/visuals/telemetry-series')
export const fetchFailureModes = () => get<FailureModesResponse>('/api/visuals/failure-modes')
export const fetchScatterSample = () => get<ScatterSampleResponse>('/api/visuals/scatter-sample')
export const fetchSurvivalCurve = () => get<SurvivalCurveResponse>('/api/visuals/survival-curve')

