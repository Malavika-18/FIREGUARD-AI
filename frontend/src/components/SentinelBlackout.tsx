import React, { useEffect, useRef, useState } from 'react'
import { Radio, Layers, Shield, BarChart3, Play, AlertCircle } from 'lucide-react'

const CHECKPOINTS = [18, 30, 42, 54, 66]
const SCENARIOS = [
  { id: 'CAL01', label: 'CAL01 — Calibration & Evaluation' },
  { id: 'BLIND01', label: 'BLIND01 — Blind Inference' },
  { id: 'BLIND02', label: 'BLIND02 — Blind Inference' },
]
const LAYER_KEYS = [
  { id: 'burning_now', label: 'Active Burning Prob' },
  { id: 'affected_now', label: 'Cumulative Affected Prob' },
  { id: 'new_affected_3', label: '30m New Spread Prob' },
  { id: 'new_affected_6', label: '60m New Spread Prob' },
  { id: 'uncertainty', label: 'Uncertainty p(1-p)' },
  { id: 'fuel_density', label: 'Terrain Fuel Density' },
]

export default function SentinelBlackout() {
  const [scenario, setScenario] = useState('CAL01')
  const [step, setStep] = useState(18)
  const [layer, setLayer] = useState('burning_now')
  const [opacity, setOpacity] = useState(0.95)
  const [rollouts, setRollouts] = useState(100)
  const [cpData, setCpData] = useState<any>(null)
  const [sensors, setSensors] = useState<any[]>([])
  const [units, setUnits] = useState<any[]>([])
  const [metrics, setMetrics] = useState<any>(null)
  const [adaptionStatus, setAdaptionStatus] = useState<any>(null)
  const [adaptionExplain, setAdaptionExplain] = useState<any>(null)
  const [hover, setHover] = useState<{ r: number; c: number; val: number } | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const canvasRef = useRef<HTMLCanvasElement | null>(null)

  const loadMissionState = async () => {
    setLoading(true)
    setError(null)
    try {
      const [cpRes, senRes, resRes, metRes, adStRes, adExRes] = await Promise.all([
        fetch(`/api/sentinel/checkpoint/${scenario}/${step}?n_rollouts=${rollouts}`),
        fetch(`/api/sentinel/sensors/${scenario}?cutoff_step=${step}`),
        fetch(`/api/sentinel/resources/${scenario}?cutoff_step=${step}`),
        fetch(`/api/sentinel/metrics/${scenario}`),
        fetch('/api/adaption/status'),
        fetch(`/api/adaption/explain?scenario_id=${scenario}&cutoff_step=${step}`, { method: 'POST' }),
      ])
      if (!cpRes.ok) throw new Error((await cpRes.json()).detail || 'Failed to load checkpoint')
      setCpData(await cpRes.json())
      if (senRes.ok) setSensors((await senRes.json()).sensors || [])
      if (resRes.ok) setUnits((await resRes.json()).units || [])
      if (metRes.ok) setMetrics(await metRes.json())
      if (adStRes.ok) setAdaptionStatus(await adStRes.json())
      if (adExRes.ok) setAdaptionExplain(await adExRes.json())
    } catch (e: any) {
      setError(e.message || 'Error loading Sentinel Blackout data')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    loadMissionState()
  }, [scenario, step])

  useEffect(() => {
    const canvas = canvasRef.current
    const grid: number[][] | undefined = cpData?.layers?.[layer]
    if (!canvas || !grid) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    ctx.clearRect(0, 0, 384, 384)
    const cellPx = 6
    for (let r = 0; r < 64; r++) {
      for (let c = 0; c < 64; c++) {
        const v = grid[r]?.[c] ?? 0
        if (layer === 'fuel_density') {
          ctx.fillStyle = `hsla(142, 65%, ${14 + v * 45}%, ${opacity})`
        } else if (layer === 'uncertainty') {
          const t = Math.min(1, v / 0.25)
          ctx.fillStyle = `hsla(45, 90%, ${12 + t * 50}%, ${opacity})`
        } else {
          const t = Math.min(1, Math.max(0, v))
          ctx.fillStyle = t < 0.02 ? `rgba(15, 23, 42, ${opacity})` : `hsla(${28 - t * 28}, 92%, ${18 + t * 48}%, ${opacity})`
        }
        ctx.fillRect(c * cellPx, r * cellPx, cellPx, cellPx)
      }
    }

    for (const u of units) {
      const [ur, uc] = u.position
      ctx.fillStyle = '#38bdf8'
      ctx.beginPath()
      ctx.arc(uc * cellPx + 3, ur * cellPx + 3, 4, 0, Math.PI * 2)
      ctx.fill()
      ctx.strokeStyle = '#ffffff'
      ctx.lineWidth = 1
      ctx.stroke()
    }
  }, [cpData, layer, opacity, units])

  const handleMouse = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const grid: number[][] | undefined = cpData?.layers?.[layer]
    if (!grid) return
    const rect = e.currentTarget.getBoundingClientRect()
    const c = Math.floor(((e.clientX - rect.left) / rect.width) * 64)
    const r = Math.floor(((e.clientY - rect.top) / rect.height) * 64)
    if (r >= 0 && r < 64 && c >= 0 && c < 64) {
      setHover({ r, c, val: grid[r]?.[c] ?? 0 })
    }
  }

  return (
    <div className="space-y-6">
      {/* Control Centre */}
      <div className="rounded-xl border border-emerald-900/60 bg-slate-900/80 p-5 flex flex-wrap items-center justify-between gap-4">
        <div>
          <span className="inline-block rounded bg-emerald-500/20 px-2 py-0.5 text-[11px] font-semibold text-emerald-300 mb-1">
            MISSION 01 — THE BLACKOUT (PARTIAL OBSERVABILITY)
          </span>
          <h2 className="text-base font-bold text-white">SENTINEL BLACKOUT Command Centre</h2>
          <p className="text-xs text-slate-400">
            Strictly causal assimilation (available_step &le; {step}) • Immutable checkpoint snapshots • 64×64 @ 100m
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <select
            value={scenario}
            onChange={(e) => setScenario(e.target.value)}
            className="rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-slate-200"
          >
            {SCENARIOS.map((s) => (
              <option key={s.id} value={s.id}>{s.label}</option>
            ))}
          </select>
          <select
            value={step}
            onChange={(e) => setStep(Number(e.target.value))}
            className="rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-slate-200"
          >
            {CHECKPOINTS.map((cp) => (
              <option key={cp} value={cp}>Checkpoint Step {cp} (T+{cp * 10}m)</option>
            ))}
          </select>
          <button
            disabled={loading}
            onClick={loadMissionState}
            className="flex items-center gap-1 rounded bg-orange-600 px-3 py-1.5 font-medium text-white hover:bg-orange-500 disabled:opacity-50"
          >
            <Play className="h-3.5 w-3.5" /> {loading ? 'Running...' : 'Run Checkpoint'}
          </button>
        </div>
      </div>

      {error && (
        <div className="flex items-center gap-2 rounded-lg border border-rose-800 bg-rose-950/60 px-4 py-2.5 text-xs text-rose-200">
          <AlertCircle className="h-4 w-4" /> {error}
        </div>
      )}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        {/* Interactive 64x64 Map */}
        <div className="lg:col-span-2 rounded-xl border border-slate-800 bg-slate-900/70 p-5 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="flex items-center gap-2">
              <Layers className="h-4 w-4 text-orange-400" />
              <select
                value={layer}
                onChange={(e) => setLayer(e.target.value)}
                className="rounded border border-slate-700 bg-slate-950 px-2 py-1 text-slate-200"
              >
                {LAYER_KEYS.map((l) => (
                  <option key={l.id} value={l.id}>{l.label}</option>
                ))}
              </select>
            </div>
            <div className="flex items-center gap-3 text-slate-400">
              <span>Opacity: {Math.round(opacity * 100)}%</span>
              <input
                type="range"
                min="0.2"
                max="1"
                step="0.05"
                value={opacity}
                onChange={(e) => setOpacity(parseFloat(e.target.value))}
              />
              <span>Rollouts M={rollouts}</span>
              <select
                value={rollouts}
                onChange={(e) => setRollouts(Number(e.target.value))}
                className="rounded border border-slate-700 bg-slate-950 px-1.5 py-0.5 text-slate-200"
              >
                <option value={100}>100</option>
                <option value={250}>250</option>
              </select>
            </div>
          </div>

          <div className="flex justify-center rounded-lg border border-slate-800 bg-slate-950 p-3">
            <canvas
              ref={canvasRef}
              width={384}
              height={384}
              onMouseMove={handleMouse}
              className="cursor-crosshair rounded border border-slate-800"
            />
          </div>
          <div className="flex justify-between text-xs text-slate-400">
            <span>{hover ? `Cell (${hover.r}, ${hover.c}) = ${hover.val.toFixed(4)}` : 'Hover grid for cell probability'}</span>
            <span>+30m Exp. New Area: <strong className="text-amber-400">{cpData?.expected_new_area_30m_ha ?? '—'} ha</strong> • +60m: <strong className="text-orange-400">{cpData?.expected_new_area_60m_ha ?? '—'} ha</strong></span>
          </div>
        </div>

        {/* Sensor Intelligence & Evaluation */}
        <div className="space-y-4 text-xs">
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-2">
            <h3 className="flex items-center gap-1.5 font-semibold uppercase tracking-wider text-slate-300">
              <Radio className="h-4 w-4 text-emerald-400" /> Sensor Reliability (LOSO)
            </h3>
            {sensors.map((s) => (
              <div key={s.source_id} className="flex items-center justify-between rounded bg-slate-950 px-3 py-2">
                <div>
                  <div className="font-semibold text-white">{s.source_id}</div>
                  <div className="text-[11px] text-slate-400">Obs: {s.observation_count} • Delayed: {s.delayed_packet_count} • Missing: {s.missing_packet_count}</div>
                </div>
                <div className="text-right font-bold text-emerald-400">{s.trust_score}</div>
              </div>
            ))}
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-2">
            <h3 className="flex items-center gap-1.5 font-semibold uppercase tracking-wider text-slate-300">
              <BarChart3 className="h-4 w-4 text-sky-400" /> Evaluation ({scenario})
            </h3>
            {metrics?.type === 'blind_inference_diagnostics_only' ? (
              <p className="text-slate-400">{metrics.note}</p>
            ) : metrics?.metrics ? (
              <div className="space-y-1 text-slate-300">
                <div>CP 54 Affected Brier: <strong>{metrics.metrics['54']?.affected_now?.brier}</strong> • IoU: <strong>{metrics.metrics['54']?.affected_now?.iou}</strong></div>
                <div>CP 66 Affected Brier: <strong>{metrics.metrics['66']?.affected_now?.brier}</strong> • IoU: <strong>{metrics.metrics['66']?.affected_now?.iou}</strong></div>
              </div>
            ) : null}
          </div>
        </div>
      </div>

      {/* Firefighting Units U1-U6 */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 space-y-3">
        <h3 className="flex items-center gap-2 text-sm font-semibold uppercase tracking-wider text-slate-300">
          <Shield className="h-4 w-4 text-sky-400" /> Firefighting Resource Intelligence (U1–U6)
        </h3>
        <div className="grid grid-cols-1 gap-3 md:grid-cols-3 text-xs">
          {units.map((u) => (
            <div key={u.unit_id} className="rounded-lg border border-slate-800 bg-slate-950 p-3 space-y-1">
              <div className="flex justify-between font-bold text-white">
                <span>{u.unit_id} ({u.start_cell})</span>
                <span className="text-sky-400">ETA {u.eta_min}m</span>
              </div>
              <div className="text-slate-400">Target: ({u.target_cell[0]}, {u.target_cell[1]}) • Cap: {u.capacity_cells} • Cooldown: {u.cooldown_min}m</div>
              <div className="text-[11px] text-slate-300">{u.reason}</div>
            </div>
          ))}
        </div>
      </div>

      {/* ADAPTION WILDFIRE INTELLIGENCE */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 space-y-3 text-xs">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-sm font-semibold uppercase tracking-wider text-slate-300">
            Adaption Wildfire Intelligence
          </h3>
          <span className={`rounded px-2 py-0.5 text-[11px] font-semibold ${adaptionStatus?.adaption_available ? 'bg-emerald-950 text-emerald-300' : 'bg-amber-950 text-amber-300'}`}>
            {adaptionExplain?.explanation_source === 'ADAPTED_CAL01_INTELLIGENCE' ? 'ADAPTED CAL01 INTELLIGENCE' : (adaptionStatus?.mode || 'LOCAL AI MODE — ADAPTION UNAVAILABLE')}
          </span>
        </div>
        {adaptionExplain?.adaption_reported_eval && (
          <div className="rounded border border-emerald-900/50 bg-emerald-950/20 px-3 py-2 text-[11px] text-emerald-200">
            Adaption-Reported Quality: <strong>Grade {adaptionExplain.adaption_reported_eval.grade_before} ({adaptionExplain.adaption_reported_eval.score_before})</strong> &rarr; <strong>Grade {adaptionExplain.adaption_reported_eval.grade_after} ({adaptionExplain.adaption_reported_eval.score_after})</strong> (+{adaptionExplain.adaption_reported_eval.improvement_percent}%)
          </div>
        )}
        {adaptionExplain && (
          <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
            <div className="rounded bg-slate-950 p-3 text-slate-300">
              <div className="font-semibold text-white mb-1">Spread Explanation</div>
              {adaptionExplain.spread_explanation}
            </div>
            <div className="rounded bg-slate-950 p-3 text-slate-300">
              <div className="font-semibold text-white mb-1">Sensor Conflict Reasoning</div>
              {adaptionExplain.sensor_conflict_explanation}
            </div>
            <div className="rounded bg-slate-950 p-3 text-slate-300">
              <div className="font-semibold text-white mb-1">Resource Reasoning</div>
              {adaptionExplain.resource_reasoning}
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
