/* Visuals and Analytics Dashboard - Deep visual insights, charts, and benchmarks */

import { useEffect, useState, useMemo } from 'react'
import {
    ResponsiveContainer,
    AreaChart,
    Area,
    LineChart,
    Line,
    BarChart,
    Bar,
    XAxis,
    YAxis,
    CartesianGrid,
    Tooltip,
    Legend,
    PieChart,
    Pie,
    Cell,
    ScatterChart,
    Scatter,
    ZAxis,
} from 'recharts'
import {
    fetchVisualsOverview,
    fetchModelBenchmarks,
    fetchTelemetrySeries,
    fetchFailureModes,
    fetchScatterSample,
    fetchSurvivalCurve,
    type VisualsOverview,
    type ModelBenchmarksResponse,
    type TelemetrySeriesResponse,
    type FailureModesResponse,
    type ScatterSampleResponse,
    type SurvivalCurveResponse,
} from '../api'

type SubView = 'benchmarks' | 'telemetry' | 'failures' | 'scatter' | 'survival'

export default function VisualsPage() {
    const [subView, setSubView] = useState<SubView>('benchmarks')
    const [loading, setLoading] = useState(true)
    const [error, setError] = useState<string | null>(null)

    // Data states
    const [overview, setOverview] = useState<VisualsOverview | null>(null)
    const [benchmarks, setBenchmarks] = useState<ModelBenchmarksResponse | null>(null)
    const [telemetry, setTelemetry] = useState<TelemetrySeriesResponse | null>(null)
    const [failureModes, setFailureModes] = useState<FailureModesResponse | null>(null)
    const [scatter, setScatter] = useState<ScatterSampleResponse | null>(null)
    const [survival, setSurvival] = useState<SurvivalCurveResponse | null>(null)

    // Interactive sensor toggle for telemetry chart
    const [selectedSensors, setSelectedSensors] = useState<Record<string, boolean>>({
        z_load: true,
        x_load: true,
        feedrate: false,
        spindle_speed: false,
        spindle_load: true,
    })

    const toggleSensor = (key: string) => {
        setSelectedSensors(prev => ({ ...prev, [key]: !prev[key] }))
    }

    const loadAllData = async () => {
        setLoading(true)
        setError(null)
        try {
            const [ov, bm, tm, fm, sc, sv] = await Promise.all([
                fetchVisualsOverview().catch(() => null),
                fetchModelBenchmarks().catch(() => null),
                fetchTelemetrySeries().catch(() => null),
                fetchFailureModes().catch(() => null),
                fetchScatterSample().catch(() => null),
                fetchSurvivalCurve().catch(() => null),
            ])
            setOverview(ov)
            setBenchmarks(bm)
            setTelemetry(tm)
            setFailureModes(fm)
            setScatter(sc)
            setSurvival(sv)
        } catch (err: any) {
            setError(err?.message || 'Failed to load visual analytics')
        } finally {
            setLoading(false)
        }
    }

    useEffect(() => {
        loadAllData()
    }, [])

    // Scatter split for Recharts
    const normalPoints = useMemo(() => {
        return (scatter?.points ?? []).filter(p => p.failed === 0)
    }, [scatter])

    const failurePoints = useMemo(() => {
        return (scatter?.points ?? []).filter(p => p.failed === 1)
    }, [scatter])

    return (
        <div className="visuals-page">
            {/* Top Overview KPI Row */}
            <div className="visuals-kpi-row">
                <div className="kpi-card">
                    <div className="kpi-icon">📡</div>
                    <div className="kpi-content">
                        <span className="kpi-label">Total Observations</span>
                        <span className="kpi-value">
                            {overview?.total_observations?.toLocaleString() ?? '103,316'}
                        </span>
                        <span className="kpi-sub">{overview?.active_sensors ?? 64} sensor channels</span>
                    </div>
                </div>

                <div className="kpi-card">
                    <div className="kpi-icon">🧠</div>
                    <div className="kpi-content">
                        <span className="kpi-label">Top Model (AI4I)</span>
                        <span className="kpi-value">{overview?.best_model ?? 'Hist Gradient Boosting'}</span>
                        <span className="kpi-sub">
                            ROC-AUC: <strong>{overview?.roc_auc ?? 0.9704}</strong> | Acc: <strong>{overview?.accuracy_pct ?? 98.7}%</strong>
                        </span>
                    </div>
                </div>

                <div className="kpi-card">
                    <div className="kpi-icon">⏱️</div>
                    <div className="kpi-content">
                        <span className="kpi-label">Estimated Remaining Life</span>
                        <span className="kpi-value" style={{ color: 'var(--clr-success)' }}>
                            {overview?.rul_hours != null ? `${overview.rul_hours} hrs` : '—'}
                        </span>
                        <span className="kpi-sub">Stage C Survival Model</span>
                    </div>
                </div>

                <div className="kpi-card">
                    <div className="kpi-icon">🎯</div>
                    <div className="kpi-content">
                        <span className="kpi-label">Trained AI Models</span>
                        <span className="kpi-value">{overview?.total_models_trained ?? 9}</span>
                        <span className="kpi-sub">Stage A, B, C + 6 Benchmark Models</span>
                    </div>
                </div>
            </div>

            {/* Sub-Navigation Bar */}
            <div className="visuals-subnav">
                <div className="subnav-buttons">
                    <button
                        className={`subnav-btn ${subView === 'benchmarks' ? 'active' : ''}`}
                        onClick={() => setSubView('benchmarks')}
                    >
                        📊 Model Benchmarks & Comparison
                    </button>
                    <button
                        className={`subnav-btn ${subView === 'telemetry' ? 'active' : ''}`}
                        onClick={() => setSubView('telemetry')}
                    >
                        ⚡ Machine Telemetry Dynamics
                    </button>
                    <button
                        className={`subnav-btn ${subView === 'failures' ? 'active' : ''}`}
                        onClick={() => setSubView('failures')}
                    >
                        🚨 Failure Modes & Variants
                    </button>
                    <button
                        className={`subnav-btn ${subView === 'scatter' ? 'active' : ''}`}
                        onClick={() => setSubView('scatter')}
                    >
                        🎯 Operating Envelope (Scatter)
                    </button>
                    <button
                        className={`subnav-btn ${subView === 'survival' ? 'active' : ''}`}
                        onClick={() => setSubView('survival')}
                    >
                        ⏳ Survival & RUL Degradation
                    </button>
                </div>

                <button className="refresh-btn" onClick={loadAllData} title="Refresh visual data">
                    🔄 Refresh
                </button>
            </div>

            {error && (
                <div className="error-banner">
                    <span>⚠️ {error}</span>
                </div>
            )}

            {/* SUB-VIEW 1: Model Benchmarks & Comparison */}
            {subView === 'benchmarks' && (
                <div className="visuals-content-grid">
                    {/* ROC-AUC & Accuracy Comparison Bar Chart */}
                    <div className="visual-card col-12">
                        <div className="card-header">
                            <div className="card-title">
                                <span>🏆</span> Candidate Models Performance Comparison (AI4I Dataset)
                            </div>
                            <span className="card-pill">Validation Set Metrics</span>
                        </div>
                        <p className="card-desc">
                            Cross-evaluation of 6 machine learning architectures tested on industrial sensor failure prediction.
                        </p>

                        <div style={{ width: '100%', height: 320 }}>
                            <ResponsiveContainer width="100%" height="100%">
                                <BarChart
                                    data={benchmarks?.models ?? []}
                                    margin={{ top: 20, right: 30, left: 10, bottom: 20 }}
                                >
                                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.07)" />
                                    <XAxis dataKey="name" stroke="var(--clr-text-dim)" tick={{ fontSize: 12 }} />
                                    <YAxis stroke="var(--clr-text-dim)" domain={[0, 100]} unit="%" />
                                    <Tooltip
                                        contentStyle={{
                                            backgroundColor: 'rgba(15, 23, 42, 0.95)',
                                            borderColor: 'rgba(255,255,255,0.1)',
                                            borderRadius: 8,
                                        }}
                                        formatter={(val: any) => [`${val}%`, '']}
                                    />
                                    <Legend />
                                    <Bar dataKey="roc_auc" name="ROC-AUC Score" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                                    <Bar dataKey="accuracy" name="Accuracy" fill="#34d399" radius={[4, 4, 0, 0]} />
                                    <Bar dataKey="f1_score" name="F1 Failure Score" fill="#f59e0b" radius={[4, 4, 0, 0]} />
                                    <Bar dataKey="avg_precision" name="Average Precision (PR-AUC)" fill="#a78bfa" radius={[4, 4, 0, 0]} />
                                </BarChart>
                            </ResponsiveContainer>
                        </div>
                    </div>

                    {/* Best Model In-Depth Test Metrics Card */}
                    <div className="visual-card col-6">
                        <div className="card-header">
                            <div className="card-title">
                                <span>⭐</span> Selected Production Model: {benchmarks?.best_model_name}
                            </div>
                            <span className="card-pill success">Optimal Threshold: {benchmarks?.best_model_threshold}</span>
                        </div>
                        <p className="card-desc">
                            Final evaluation on unseen test split (2,000 industrial machines). High precision prevents costly false alarms.
                        </p>

                        <div className="metrics-chip-grid">
                            <div className="metric-chip">
                                <span className="chip-label">Test ROC-AUC</span>
                                <span className="chip-value text-accent">{benchmarks?.test_metrics?.roc_auc ?? 97.0}%</span>
                                <span className="chip-desc">Discriminative Power</span>
                            </div>
                            <div className="metric-chip">
                                <span className="chip-label">Failure Precision</span>
                                <span className="chip-value text-success">{benchmarks?.test_metrics?.precision ?? 90.4}%</span>
                                <span className="chip-desc">Low False Positives</span>
                            </div>
                            <div className="metric-chip">
                                <span className="chip-label">Failure Recall</span>
                                <span className="chip-value text-warning">{benchmarks?.test_metrics?.recall ?? 69.1}%</span>
                                <span className="chip-desc">Catches True Failures</span>
                            </div>
                            <div className="metric-chip">
                                <span className="chip-label">Overall Accuracy</span>
                                <span className="chip-value text-accent">{benchmarks?.test_metrics?.accuracy ?? 98.7}%</span>
                                <span className="chip-desc">Across All States</span>
                            </div>
                            <div className="metric-chip">
                                <span className="chip-label">PR-AUC</span>
                                <span className="chip-value text-purple">{benchmarks?.test_metrics?.avg_precision ?? 84.7}%</span>
                                <span className="chip-desc">Imbalanced Target Curve</span>
                            </div>
                            <div className="metric-chip">
                                <span className="chip-label">F1-Score</span>
                                <span className="chip-value text-orange">{benchmarks?.test_metrics?.f1_score ?? 78.3}%</span>
                                <span className="chip-desc">Harmonic Mean</span>
                            </div>
                        </div>
                    </div>

                    {/* Feature Importance Bar Chart */}
                    <div className="visual-card col-6">
                        <div className="card-header">
                            <div className="card-title">
                                <span>🔍</span> Feature Importance & Failure Predictors
                            </div>
                            <span className="card-pill">SHAP / Split Importance</span>
                        </div>
                        <p className="card-desc">
                            Relative contribution of sensory inputs toward predicting machine breakdown.
                        </p>

                        <div style={{ width: '100%', height: 260 }}>
                            <ResponsiveContainer width="100%" height="100%">
                                <BarChart
                                    layout="vertical"
                                    data={benchmarks?.feature_importances ?? []}
                                    margin={{ top: 10, right: 30, left: 90, bottom: 10 }}
                                >
                                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.07)" />
                                    <XAxis type="number" unit="%" stroke="var(--clr-text-dim)" domain={[0, 40]} />
                                    <YAxis dataKey="feature" type="category" stroke="var(--clr-text-dim)" tick={{ fontSize: 11 }} />
                                    <Tooltip
                                        contentStyle={{
                                            backgroundColor: 'rgba(15, 23, 42, 0.95)',
                                            borderColor: 'rgba(255,255,255,0.1)',
                                            borderRadius: 8,
                                        }}
                                        formatter={(val: any) => [`${val}%`, 'Importance Weight']}
                                    />
                                    <Bar dataKey="importance" fill="#818cf8" radius={[0, 4, 4, 0]} />
                                </BarChart>
                            </ResponsiveContainer>
                        </div>
                    </div>
                </div>
            )}

            {/* SUB-VIEW 2: Machine Telemetry Dynamics */}
            {subView === 'telemetry' && (
                <div className="visuals-content-grid">
                    <div className="visual-card col-12">
                        <div className="card-header">
                            <div className="card-title">
                                <span>⚡</span> MTConnect High-Frequency Multi-Sensor Timeline (OKUMA Machine)
                            </div>
                            <span className="card-pill">Nov 2, 2026 Telemetry Stream</span>
                        </div>
                        <p className="card-desc">
                            Time-synchronized axis loads, spindle rotary speed, and path feedrate. Toggle sensors below to isolate signals:
                        </p>

                        {/* Sensor Selector Pills */}
                        <div className="sensor-toggle-bar">
                            {telemetry?.sensors?.map(s => {
                                const active = !!selectedSensors[s.key]
                                return (
                                    <button
                                        key={s.id}
                                        className={`sensor-pill ${active ? 'active' : ''}`}
                                        style={{
                                            borderColor: s.color,
                                            backgroundColor: active ? `${s.color}22` : 'transparent',
                                            color: active ? s.color : 'var(--clr-text-dim)',
                                        }}
                                        onClick={() => toggleSensor(s.key as string)}
                                    >
                                        <span className="pill-dot" style={{ backgroundColor: s.color }} />
                                        {s.name} ({s.unit})
                                    </button>
                                )
                            })}
                        </div>

                        {/* Interactive Timeline Chart */}
                        <div style={{ width: '100%', height: 350, marginTop: 16 }}>
                            <ResponsiveContainer width="100%" height="100%">
                                <LineChart
                                    data={telemetry?.series ?? []}
                                    margin={{ top: 20, right: 30, left: 10, bottom: 20 }}
                                >
                                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.07)" />
                                    <XAxis dataKey="time" stroke="var(--clr-text-dim)" tick={{ fontSize: 11 }} />
                                    <YAxis stroke="var(--clr-text-dim)" />
                                    <Tooltip
                                        contentStyle={{
                                            backgroundColor: 'rgba(15, 23, 42, 0.95)',
                                            borderColor: 'rgba(255,255,255,0.1)',
                                            borderRadius: 8,
                                        }}
                                    />
                                    <Legend />
                                    {selectedSensors.z_load && (
                                        <Line
                                            type="monotone"
                                            dataKey="z_load"
                                            name="Z-Axis Load (%)"
                                            stroke="#38bdf8"
                                            strokeWidth={2}
                                            dot={false}
                                        />
                                    )}
                                    {selectedSensors.x_load && (
                                        <Line
                                            type="monotone"
                                            dataKey="x_load"
                                            name="X-Axis Load (%)"
                                            stroke="#818cf8"
                                            strokeWidth={2}
                                            dot={false}
                                        />
                                    )}
                                    {selectedSensors.feedrate && (
                                        <Line
                                            type="monotone"
                                            dataKey="feedrate"
                                            name="Feedrate (mm/s)"
                                            stroke="#34d399"
                                            strokeWidth={2}
                                            dot={false}
                                        />
                                    )}
                                    {selectedSensors.spindle_speed && (
                                        <Line
                                            type="monotone"
                                            dataKey="spindle_speed"
                                            name="Spindle Speed (rpm)"
                                            stroke="#f59e0b"
                                            strokeWidth={2}
                                            dot={false}
                                        />
                                    )}
                                    {selectedSensors.spindle_load && (
                                        <Line
                                            type="monotone"
                                            dataKey="spindle_load"
                                            name="Spindle Load (%)"
                                            stroke="#f87171"
                                            strokeWidth={2}
                                            dot={false}
                                        />
                                    )}
                                </LineChart>
                            </ResponsiveContainer>
                        </div>
                    </div>

                    {/* Sensor Summary Stats Cards */}
                    <div className="visual-card col-4">
                        <div className="card-header">
                            <span className="card-title">Z-Axis Load (LZ1load)</span>
                            <span className="card-pill info">Position Load</span>
                        </div>
                        <div className="stats-box">
                            <div className="stat-line"><span>Max Observed:</span> <strong>175.0%</strong></div>
                            <div className="stat-line"><span>Mean In-Cut:</span> <strong>13.0%</strong></div>
                            <div className="stat-line"><span>Unit:</span> <strong>Percent (%)</strong></div>
                        </div>
                    </div>

                    <div className="visual-card col-4">
                        <div className="card-header">
                            <span className="card-title">X-Axis Load (LX1load)</span>
                            <span className="card-pill info">Cross Load</span>
                        </div>
                        <div className="stats-box">
                            <div className="stat-line"><span>Max Observed:</span> <strong>127.0%</strong></div>
                            <div className="stat-line"><span>Mean In-Cut:</span> <strong>50.2%</strong></div>
                            <div className="stat-line"><span>Unit:</span> <strong>Percent (%)</strong></div>
                        </div>
                    </div>

                    <div className="visual-card col-4">
                        <div className="card-header">
                            <span className="card-title">Spindle 1 (LS1speed)</span>
                            <span className="card-pill warning">Rotary Drive</span>
                        </div>
                        <div className="stats-box">
                            <div className="stat-line"><span>Peak Velocity:</span> <strong>2,110 rpm</strong></div>
                            <div className="stat-line"><span>Operating Mean:</span> <strong>797 rpm</strong></div>
                            <div className="stat-line"><span>Unit:</span> <strong>RPM</strong></div>
                        </div>
                    </div>
                </div>
            )}

            {/* SUB-VIEW 3: Failure Modes & Machine Variants */}
            {subView === 'failures' && (
                <div className="visuals-content-grid">
                    {/* Failure Modes Donut / Pie Chart */}
                    <div className="visual-card col-6">
                        <div className="card-header">
                            <div className="card-title">
                                <span>🚨</span> Failure Modes Distribution
                            </div>
                            <span className="card-pill danger">339 Documented Failures</span>
                        </div>
                        <p className="card-desc">
                            Breakdown of root-cause physical failure mechanisms in the AI4I industrial fleet.
                        </p>

                        <div style={{ width: '100%', height: 280 }}>
                            <ResponsiveContainer width="100%" height="100%">
                                <PieChart>
                                    <Pie
                                        data={failureModes?.failure_modes ?? []}
                                        dataKey="count"
                                        nameKey="mode"
                                        cx="50%"
                                        cy="50%"
                                        innerRadius={65}
                                        outerRadius={105}
                                        paddingAngle={4}
                                    >
                                        {failureModes?.failure_modes?.map((entry, index) => (
                                            <Cell key={`cell-${index}`} fill={entry.color} />
                                        ))}
                                    </Pie>
                                    <Tooltip
                                        contentStyle={{
                                            backgroundColor: 'rgba(15, 23, 42, 0.95)',
                                            borderColor: 'rgba(255,255,255,0.1)',
                                            borderRadius: 8,
                                        }}
                                        formatter={(val: any, name: any) => [`${val} occurrences`, name]}
                                    />
                                    <Legend />
                                </PieChart>
                            </ResponsiveContainer>
                        </div>
                    </div>

                    {/* Machine Variant Breakdown Bar Chart */}
                    <div className="visual-card col-6">
                        <div className="card-header">
                            <div className="card-title">
                                <span>🏷️</span> Failure Rate by Machine Quality Variant
                            </div>
                            <span className="card-pill">L vs M vs H Series</span>
                        </div>
                        <p className="card-desc">
                            Low (L) variants exhibit the highest failure probability compared to heavy-duty High (H) units.
                        </p>

                        <div style={{ width: '100%', height: 280 }}>
                            <ResponsiveContainer width="100%" height="100%">
                                <BarChart
                                    data={failureModes?.type_breakdown ?? []}
                                    margin={{ top: 20, right: 30, left: 10, bottom: 20 }}
                                >
                                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.07)" />
                                    <XAxis dataKey="label" stroke="var(--clr-text-dim)" tick={{ fontSize: 11 }} />
                                    <YAxis stroke="var(--clr-text-dim)" unit="%" domain={[0, 6]} />
                                    <Tooltip
                                        contentStyle={{
                                            backgroundColor: 'rgba(15, 23, 42, 0.95)',
                                            borderColor: 'rgba(255,255,255,0.1)',
                                            borderRadius: 8,
                                        }}
                                        formatter={(val: any) => [`${val}%`, 'Failure Rate']}
                                    />
                                    <Bar dataKey="failure_rate" name="Failure Rate (%)" fill="#f43f5e" radius={[4, 4, 0, 0]} />
                                </BarChart>
                            </ResponsiveContainer>
                        </div>
                    </div>

                    {/* Sensor Shift: Normal vs Failed Machines */}
                    <div className="visual-card col-12">
                        <div className="card-header">
                            <div className="card-title">
                                <span>⚖️</span> Mean Operational Sensor Values: Normal vs Failing Machines
                            </div>
                            <span className="card-pill">Degradation Signatures</span>
                        </div>
                        <p className="card-desc">
                            Notice significant shifts: Failing machines endure 32% higher torque (53.7 Nm vs 39.6 Nm) and 35% higher tool wear (143.8 min vs 106.7 min).
                        </p>

                        <div className="comparison-table-wrapper">
                            <table className="comparison-table">
                                <thead>
                                    <tr>
                                        <th>Parameter</th>
                                        <th>Normal Operation Mean</th>
                                        <th>Failing Machine Mean</th>
                                        <th>Delta Impact</th>
                                        <th>Unit</th>
                                    </tr>
                                </thead>
                                <tbody>
                                    {failureModes?.sensor_comparison?.map((row, idx) => {
                                        const diff = ((row.failed - row.normal) / (row.normal || 1)) * 100
                                        const isHigh = diff > 0
                                        return (
                                            <tr key={idx}>
                                                <td className="param-cell"><strong>{row.parameter}</strong></td>
                                                <td className="normal-cell">{row.normal}</td>
                                                <td className="failed-cell">{row.failed}</td>
                                                <td className={isHigh ? 'delta-high' : 'delta-low'}>
                                                    {diff > 0 ? `+${diff.toFixed(1)}%` : `${diff.toFixed(1)}%`}
                                                </td>
                                                <td className="unit-cell">{row.unit}</td>
                                            </tr>
                                        )
                                    })}
                                </tbody>
                            </table>
                        </div>
                    </div>
                </div>
            )}

            {/* SUB-VIEW 4: Operating Envelope & Scatter */}
            {subView === 'scatter' && (
                <div className="visuals-content-grid">
                    <div className="visual-card col-12">
                        <div className="card-header">
                            <div className="card-title">
                                <span>🎯</span> Safe Operating Envelope: Torque vs Rotational Speed
                            </div>
                            <span className="card-pill warning">250 Machine Data Points</span>
                        </div>
                        <p className="card-desc">
                            Failures cluster sharply in two zones: (1) <strong>Excess Torque (&gt; 60 Nm)</strong> caused by tool bluntness and overstrain, and (2) <strong>Hyper-Speed (&gt; 2,600 rpm) with low torque</strong> characteristic of power failures.
                        </p>

                        <div style={{ width: '100%', height: 420 }}>
                            <ResponsiveContainer width="100%" height="100%">
                                <ScatterChart
                                    margin={{ top: 20, right: 30, left: 20, bottom: 30 }}
                                >
                                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.07)" />
                                    <XAxis
                                        type="number"
                                        dataKey="speed"
                                        name="Rotational Speed"
                                        unit=" rpm"
                                        stroke="var(--clr-text-dim)"
                                        domain={[1100, 3000]}
                                    />
                                    <YAxis
                                        type="number"
                                        dataKey="torque"
                                        name="Torque"
                                        unit=" Nm"
                                        stroke="var(--clr-text-dim)"
                                        domain={[0, 80]}
                                    />
                                    <ZAxis dataKey="tool_wear" range={[40, 180]} name="Tool Wear (min)" />
                                    <Tooltip
                                        contentStyle={{
                                            backgroundColor: 'rgba(15, 23, 42, 0.95)',
                                            borderColor: 'rgba(255,255,255,0.1)',
                                            borderRadius: 8,
                                        }}
                                        formatter={(val: any, name: any) => [val, name]}
                                    />
                                    <Legend />
                                    <Scatter
                                        name="Normal Machines (✅ OK)"
                                        data={normalPoints}
                                        fill="#10b981"
                                        fillOpacity={0.65}
                                    />
                                    <Scatter
                                        name="Failed Machines (⚠️ FAILURE)"
                                        data={failurePoints}
                                        fill="#ef4444"
                                        fillOpacity={0.9}
                                    />
                                </ScatterChart>
                            </ResponsiveContainer>
                        </div>
                    </div>
                </div>
            )}

            {/* SUB-VIEW 5: Survival & RUL Degradation */}
            {subView === 'survival' && (
                <div className="visuals-content-grid">
                    {/* Weibull Survival Curve Chart */}
                    <div className="visual-card col-8">
                        <div className="card-header">
                            <div className="card-title">
                                <span>⏳</span> Stage C: Survival Probability Curve S(t)
                            </div>
                            <span className="card-pill success">
                                {survival?.distribution ?? 'Weibull AFT Model'} (k={survival?.shape_parameter ?? '—'})
                            </span>
                        </div>
                        <p className="card-desc">
                            Estimated probability that a machine component survives beyond operating age <em>t</em>. The inflection point marks accelerated wearout degradation.
                        </p>

                        <div style={{ width: '100%', height: 320 }}>
                            <ResponsiveContainer width="100%" height="100%">
                                <AreaChart
                                    data={survival?.curve ?? []}
                                    margin={{ top: 20, right: 30, left: 10, bottom: 20 }}
                                >
                                    <defs>
                                        <linearGradient id="survivalGrad" x1="0" y1="0" x2="0" y2="1">
                                            <stop offset="5%" stopColor="#3b82f6" stopOpacity={0.5} />
                                            <stop offset="95%" stopColor="#3b82f6" stopOpacity={0.0} />
                                        </linearGradient>
                                        <linearGradient id="failureGrad" x1="0" y1="0" x2="0" y2="1">
                                            <stop offset="5%" stopColor="#ef4444" stopOpacity={0.4} />
                                            <stop offset="95%" stopColor="#ef4444" stopOpacity={0.0} />
                                        </linearGradient>
                                    </defs>
                                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.07)" />
                                    <XAxis dataKey="hours" stroke="var(--clr-text-dim)" unit=" hrs" />
                                    <YAxis stroke="var(--clr-text-dim)" domain={[0, 100]} unit="%" />
                                    <Tooltip
                                        contentStyle={{
                                            backgroundColor: 'rgba(15, 23, 42, 0.95)',
                                            borderColor: 'rgba(255,255,255,0.1)',
                                            borderRadius: 8,
                                        }}
                                        formatter={(val: any) => [`${val}%`, '']}
                                    />
                                    <Legend />
                                    <Area
                                        type="monotone"
                                        dataKey="survival_prob"
                                        name="Survival Probability S(t)"
                                        stroke="#3b82f6"
                                        strokeWidth={2}
                                        fill="url(#survivalGrad)"
                                    />
                                    <Area
                                        type="monotone"
                                        dataKey="failure_prob"
                                        name="Cumulative Failure Probability F(t)"
                                        stroke="#ef4444"
                                        strokeWidth={2}
                                        fill="url(#failureGrad)"
                                    />
                                </AreaChart>
                            </ResponsiveContainer>
                        </div>
                    </div>

                    {/* Multi-Horizon Risk Bar Chart */}
                    <div className="visual-card col-4">
                        <div className="card-header">
                            <div className="card-title">
                                <span>🎯</span> Multi-Horizon Failure Risk
                            </div>
                            <span className="card-pill info">Stage B Predictions</span>
                        </div>
                        <p className="card-desc">
                            Calibrated probability of machine breakdown within the upcoming operational horizons:
                        </p>

                        <div className="horizon-risk-list">
                            {survival?.horizons?.map((h, i) => (
                                <div key={i} className="horizon-risk-item">
                                    <div className="horizon-item-header">
                                        <span className="horizon-name">Within {h.horizon}</span>
                                        <span className="horizon-badge" style={{ backgroundColor: `${h.color}22`, color: h.color }}>
                                            {h.risk_level}
                                        </span>
                                    </div>
                                    <div className="progress-bar-bg">
                                        <div
                                            className="progress-bar-fill"
                                            style={{
                                                width: `${Math.min(100, Math.max(5, h.probability * 30))}%`,
                                                backgroundColor: h.color,
                                            }}
                                        />
                                    </div>
                                    <span className="horizon-prob-text">Probability: <strong>{h.probability}%</strong></span>
                                </div>
                            ))}
                        </div>

                        <div className="rul-highlight-box">
                            <span className="rul-box-label">Current Stage C Estimate:</span>
                            <span className="rul-box-value">
                                {survival?.current_rul_hours != null ? `${survival.current_rul_hours} Operating Hours` : 'Unavailable'}
                            </span>
                            <span className="rul-box-sub">
                                Operating age: {survival?.operating_age_hours ?? 0}h (active runtime)
                            </span>
                        </div>
                    </div>
                </div>
            )}
        </div>
    )
}
