import { useEffect, useState } from 'react'
import {
  Flame,
  Activity,
  Map,
  Brain,
  Shield,
  Sliders,
  BarChart3,
  Database,
  Play,
  Pause,
  RotateCcw,
  StepForward,
  Sparkles,
  Compass,
} from 'lucide-react'
import { api } from './api/client'
import DigitalTwinCanvas from './components/DigitalTwinCanvas'
import DatasetManager from './components/DatasetManager'
import AgentMonitor from './components/AgentMonitor'
import GuidedDemo from './components/GuidedDemo'
import SentinelBlackout from './components/SentinelBlackout'

type TabId =
  | 'command'
  | 'twin'
  | 'ai'
  | 'ops'
  | 'optimize'
  | 'scenario'
  | 'eval'
  | 'data'
  | 'demo'
  | 'sentinel'

const TABS: { id: TabId; label: string; icon: any }[] = [
  { id: 'sentinel', label: 'Sentinel Blackout', icon: Flame },
  { id: 'demo', label: 'Guided Demo', icon: Compass },
  { id: 'command', label: 'Command Centre', icon: Activity },
  { id: 'twin', label: 'Digital Twin', icon: Map },
  { id: 'ai', label: 'AI Intelligence', icon: Brain },
  { id: 'ops', label: 'Firefighting Ops', icon: Shield },
  { id: 'optimize', label: 'Optimisation', icon: Sparkles },
  { id: 'scenario', label: 'Scenario Lab', icon: Sliders },
  { id: 'eval', label: 'Evaluation', icon: BarChart3 },
  { id: 'data', label: 'Data Lab', icon: Database },
]

export default function App() {
  const [tab, setTab] = useState<TabId>('command')
  const [backendOk, setBackendOk] = useState<boolean | null>(null)
  const [simId, setSimId] = useState<string | null>(null)
  const [clockMin, setClockMin] = useState(0)
  const [isPlaying, setIsPlaying] = useState(false)
  const [seed, setSeed] = useState(42)
  const [layerName, setLayerName] = useState('fire_state')
  const [grid, setGrid] = useState<(number | null)[][] | null>(null)
  const [metrics, setMetrics] = useState<any>(null)
  const [aiRisk, setAiRisk] = useState<any>(null)
  const [optResult, setOptResult] = useState<any>(null)
  const [errorMsg, setErrorMsg] = useState<string | null>(null)

  useEffect(() => {
    api.health().then(() => setBackendOk(true)).catch(() => setBackendOk(false))
  }, [])

  const initDemoAndSim = async () => {
    try {
      setErrorMsg(null)
      await api.processDemo()
      const created = await api.createSim([[31, 29]], seed)
      setSimId(created.sim_id)
      const stepped = await api.stepSim(created.sim_id)
      setMetrics(stepped.metrics)
      setClockMin(stepped.metrics.timestamp_min)
      setGrid(stepped.state_grid)
      setLayerName('fire_state')
    } catch (e: any) {
      setErrorMsg(e.message || 'Failed to initialize simulation')
    }
  }

  const handleStep = async () => {
    if (!simId) return
    const res = await api.stepSim(simId)
    if (res.metrics) {
      setMetrics(res.metrics)
      setClockMin(res.metrics.timestamp_min)
      setGrid(res.state_grid)
    }
  }

  const handleReset = async () => {
    if (!simId) return
    setIsPlaying(false)
    await api.resetSim(simId)
    setClockMin(0)
    await handleStep()
  }

  useEffect(() => {
    if (!isPlaying || !simId) return
    const timer = setInterval(() => {
      handleStep()
    }, 1000)
    return () => clearInterval(timer)
  }, [isPlaying, simId])

  const loadLayer = async (name: string) => {
    setLayerName(name)
    if (name === 'fire_state') return
    try {
      const res = await api.getLayer(name)
      setGrid(res.data)
    } catch (e: any) {
      setErrorMsg(e.message)
    }
  }

  const runAiIntelligence = async () => {
    try {
      setErrorMsg(null)
      const res = await api.ignitionRisk(seed)
      setAiRisk(res)
      setGrid(res.risk_grid)
      setLayerName('ignition_risk')
    } catch (e: any) {
      setErrorMsg(e.message)
    }
  }

  const runOptimisation = async () => {
    try {
      setErrorMsg(null)
      const res = await api.compareStrategies({
        ignition_cells: [[31, 29], [24, 38]],
        random_seed: seed,
        total_steps: 12,
        w1_burned_area: 1.0,
        w2_containment_time: 0.25,
        w3_resource_consumption: 0.1,
        w4_travel_distance: 0.005,
        w5_asset_exposure: 2.0,
      })
      setOptResult(res)
    } catch (e: any) {
      setErrorMsg(e.message)
    }
  }

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <header className="border-b border-slate-800 bg-slate-900/90 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-6 py-3.5">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-orange-500/20 text-orange-400">
              <Flame className="h-6 w-6" />
            </div>
            <div>
              <h1 className="text-lg font-bold tracking-tight text-white">FIREGUARD AI</h1>
              <p className="text-xs text-slate-400">Autonomous Wildfire Digital Twin &amp; Containment Intelligence</p>
            </div>
          </div>
          <div className="flex items-center gap-3 text-xs">
            <span className={`rounded-full px-2.5 py-1 ${backendOk ? 'bg-emerald-950 text-emerald-300 border border-emerald-800' : 'bg-rose-950 text-rose-300 border border-rose-800'}`}>
              {backendOk ? 'Backend Online' : 'Backend Offline'}
            </span>
            <button
              onClick={initDemoAndSim}
              className="rounded-md bg-orange-600 px-3 py-1.5 font-medium text-white hover:bg-orange-500"
            >
              Initialize Nilgiris Digital Twin
            </button>
          </div>
        </div>
        <nav className="mx-auto flex max-w-7xl gap-1 overflow-x-auto px-6 pb-2">
          {TABS.map((t) => {
            const Icon = t.icon
            const active = tab === t.id
            return (
              <button
                key={t.id}
                onClick={() => setTab(t.id)}
                className={`flex items-center gap-1.5 whitespace-nowrap rounded-md px-3 py-1.5 text-xs font-medium transition ${
                  active ? 'bg-orange-500/20 text-orange-300 border border-orange-500/40' : 'text-slate-400 hover:bg-slate-800 hover:text-slate-200'
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                {t.label}
              </button>
            )
          })}
        </nav>
      </header>

      <main className="mx-auto max-w-7xl px-6 py-6 space-y-6">
        {errorMsg && (
          <div className="rounded-lg border border-rose-800 bg-rose-950/60 px-4 py-2.5 text-xs text-rose-200">
            {errorMsg}
          </div>
        )}

        {(tab === 'command' || tab === 'twin') && (
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
            <div className="lg:col-span-2 rounded-xl border border-slate-800 bg-slate-900/70 p-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <button onClick={() => setIsPlaying(!isPlaying)} disabled={!simId} className="flex items-center gap-1 rounded bg-slate-800 px-2.5 py-1 text-xs hover:bg-slate-700 disabled:opacity-40">
                    {isPlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                    {isPlaying ? 'Pause' : 'Play'}
                  </button>
                  <button onClick={handleStep} disabled={!simId} className="flex items-center gap-1 rounded bg-slate-800 px-2.5 py-1 text-xs hover:bg-slate-700 disabled:opacity-40">
                    <StepForward className="h-3.5 w-3.5" /> Step (+10m)
                  </button>
                  <button onClick={handleReset} disabled={!simId} className="flex items-center gap-1 rounded bg-slate-800 px-2.5 py-1 text-xs hover:bg-slate-700 disabled:opacity-40">
                    <RotateCcw className="h-3.5 w-3.5" /> Reset
                  </button>
                </div>
                <select
                  value={layerName}
                  onChange={(e) => loadLayer(e.target.value)}
                  className="rounded border border-slate-700 bg-slate-950 px-2.5 py-1 text-xs text-slate-200"
                >
                  <option value="fire_state">Fire State</option>
                  <option value="elevation">Elevation</option>
                  <option value="slope">Slope</option>
                  <option value="vegetation">Vegetation / Fuel</option>
                  <option value="fuel_moisture">Fuel Moisture</option>
                </select>
              </div>
              <DigitalTwinCanvas
                grid={grid}
                layerName={layerName}
                clockMin={clockMin}
                onCellClick={async (r, c) => {
                  if (simId) {
                    await api.igniteCell(simId, [[r, c]])
                    await handleStep()
                  }
                }}
              />
            </div>

            <div className="space-y-4">
              <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 space-y-3 text-xs">
                <h2 className="font-semibold uppercase tracking-wider text-slate-300">Telemetry</h2>
                <div className="grid grid-cols-2 gap-3">
                  <div className="rounded-lg bg-slate-950 p-3">
                    <div className="text-slate-400">Simulation Clock</div>
                    <div className="text-lg font-bold text-white">T+{clockMin} min</div>
                  </div>
                  <div className="rounded-lg bg-slate-950 p-3">
                    <div className="text-slate-400">Burned Area</div>
                    <div className="text-lg font-bold text-orange-400">{metrics?.total_affected_ha ?? 0} ha</div>
                  </div>
                  <div className="rounded-lg bg-slate-950 p-3">
                    <div className="text-slate-400">Active Hotspots</div>
                    <div className="text-lg font-bold text-amber-400">{metrics?.active_burning_cells ?? 0}</div>
                  </div>
                  <div className="rounded-lg bg-slate-950 p-3">
                    <div className="text-slate-400">Perimeter Cells</div>
                    <div className="text-lg font-bold text-sky-400">{metrics?.perimeter_cells ?? 0}</div>
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}

        {tab === 'ai' && (
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-300">AI &amp; Heuristic Risk Intelligence</h2>
              <button onClick={runAiIntelligence} className="rounded-md bg-orange-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-orange-500">
                Compute Ignition Risk
              </button>
            </div>
            {aiRisk && (
              <div className="grid grid-cols-1 gap-4 md:grid-cols-2 text-xs">
                <div className="rounded-lg bg-slate-950 p-4 space-y-2">
                  <div>Model Type: <strong className="text-amber-400">{aiRisk.model_type}</strong></div>
                  <div>ML Prediction: <strong>{String(aiRisk.is_ml_prediction)}</strong></div>
                  <div className="text-slate-400">{aiRisk.evaluation?.message}</div>
                </div>
                <div className="rounded-lg bg-slate-950 p-4 space-y-1">
                  <div className="font-semibold text-slate-300 mb-1">Feature Weights / Importances</div>
                  {Object.entries(aiRisk.feature_importance || {}).map(([k, v]) => (
                    <div key={k} className="flex justify-between text-slate-400">
                      <span>{k}</span>
                      <span className="text-slate-200">{String(v)}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}

        {tab === 'ops' && <AgentMonitor />}

        {(tab === 'optimize' || tab === 'eval') && (
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-300">Strategy Comparison &amp; Evaluation</h2>
              <button onClick={runOptimisation} className="rounded-md bg-emerald-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-emerald-500">
                Run Strategy A / B / C Comparison
              </button>
            </div>
            {optResult && (
              <div className="grid grid-cols-1 gap-4 md:grid-cols-3 text-xs">
                {[optResult.strategy_a_no_intervention, optResult.strategy_b_baseline, optResult.strategy_c_optimised].map((s: any) => (
                  <div key={s.strategy} className="rounded-lg border border-slate-800 bg-slate-950 p-4 space-y-2">
                    <div className="font-bold text-white">{s.strategy}</div>
                    <div>Objective J: <strong className="text-orange-400">{s.objective_J}</strong></div>
                    <div>Burned Area: <strong>{s.summary.final_burned_ha} ha</strong></div>
                    <div>Resource Used: <strong>{s.summary.total_resource_used}</strong></div>
                    <div>Travel Distance: <strong>{s.summary.total_travel_m} m</strong></div>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {tab === 'scenario' && (
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 space-y-4 text-xs">
            <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-300">Scenario Lab</h2>
            <label className="block max-w-xs space-y-1">
              <span className="text-slate-400">Reproducible Random Seed</span>
              <input
                type="number"
                value={seed}
                onChange={(e) => setSeed(parseInt(e.target.value || '42', 10))}
                className="w-full rounded border border-slate-700 bg-slate-950 px-3 py-1.5 text-slate-200"
              />
            </label>
          </div>
        )}

        {tab === 'data' && <DatasetManager />}
        {tab === 'demo' && <GuidedDemo />}
        {tab === 'sentinel' && <SentinelBlackout />}
      </main>
    </div>
  )
}
