import { useState } from 'react'
import { Shield, Play, Navigation, Battery } from 'lucide-react'

interface UnitState {
  unit_id: string
  position: [number, number]
  status: string
  remaining_resource: number
  capacity: number
  current_target: [number, number] | null
  current_route: [number, number][]
  travelled_distance_m: number
  eta_minutes: number
  task_history: { clock_min: number; action: string; target: number[] }[]
}

export default function AgentMonitor() {
  const [units, setUnits] = useState<UnitState[]>([])
  const [routingMode, setRoutingMode] = useState<string>('')
  const [loading, setLoading] = useState(false)

  const runSimulation = async () => {
    setLoading(true)
    try {
      const res = await fetch('/api/agents/simulate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ total_steps: 12, random_seed: 42 }),
      })
      if (res.ok) {
        const data = await res.json()
        setUnits(data.final_units || [])
        setRoutingMode(data.routing_mode || '')
      }
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="flex items-center gap-2 text-sm font-semibold uppercase tracking-wider text-slate-300">
            <Shield className="h-4 w-4 text-sky-400" />
            Virtual Firefighting Unit Coordination
          </h2>
          <p className="text-xs text-slate-400">
            Virtual simulation units only — not actual dispatched emergency services.
            {routingMode && ` Routing: ${routingMode}.`}
          </p>
        </div>
        <button
          disabled={loading}
          onClick={runSimulation}
          className="flex items-center gap-1.5 rounded-md bg-sky-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-sky-500 disabled:opacity-50"
        >
          <Play className="h-3.5 w-3.5" />
          {loading ? 'Simulating...' : 'Run Coordinated Containment'}
        </button>
      </div>

      {units.length > 0 && (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
          {units.map((u) => (
            <div key={u.unit_id} className="rounded-lg border border-slate-800 bg-slate-950/70 p-4 space-y-2 text-xs">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-white">{u.unit_id}</span>
                <span className="rounded bg-slate-800 px-2 py-0.5 text-[11px] text-sky-300">{u.status}</span>
              </div>
              <div className="flex items-center gap-2 text-slate-400">
                <Navigation className="h-3.5 w-3.5" />
                <span>Pos: ({u.position[0]}, {u.position[1]})</span>
                <span>• Dist: {u.travelled_distance_m}m</span>
                <span>• ETA: {u.eta_minutes}m</span>
              </div>
              <div className="flex items-center gap-2 text-slate-400">
                <Battery className="h-3.5 w-3.5 text-emerald-400" />
                <span>Resource: {u.remaining_resource} / {u.capacity}</span>
              </div>
              <div className="text-slate-400">
                Target: {u.current_target ? `(${u.current_target[0]}, ${u.current_target[1]})` : 'None'}
                {' • '}Tasks: {u.task_history.length}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
