import { useState } from 'react'
import { Compass, RotateCcw, Play, Download, CheckCircle2 } from 'lucide-react'

const DEMO_STEPS = [
  { step: 1, title: 'Inspect Environment', desc: 'Load 64×64 Nilgiris-inspired terrain, slope, fuel classes, and critical assets (DEMO DATA).' },
  { step: 2, title: 'Introduce Ignition', desc: 'Place initial wildfire ignition at cell (31, 29) on the 100m × 100m grid.' },
  { step: 3, title: 'Watch Propagation', desc: 'Advance 10-minute steps to observe wind- and slope-driven cellular spread.' },
  { step: 4, title: 'Inspect Forecast', desc: 'Review +10m, +30m, +60m, and +120m spread horizons and ensemble uncertainty.' },
  { step: 5, title: 'Deploy Agents', desc: 'Dispatch 3 virtual firefighting units using A* pathfinding and finite resources.' },
  { step: 6, title: 'Trigger Wind Shift', desc: 'At T+50m, wind shifts +55° and +3.0 m/s, altering spread direction.' },
  { step: 7, title: 'Observe Dynamic Reassignment', desc: 'FIREGUARD recalculates threat priorities and reassigns available units.' },
  { step: 8, title: 'Compare Containment Strategies', desc: 'Evaluate No Intervention vs. Nearest-Unit Baseline vs. FIREGUARD Optimised.' },
  { step: 9, title: 'Generate Final Evaluation Report', desc: 'Export reproducible JSON report with seed, provenance, and objective J.' },
]

export default function GuidedDemo() {
  const [activeStep, setActiveStep] = useState(1)
  const [status, setStatus] = useState<string | null>(null)
  const [report, setReport] = useState<any>(null)
  const [loading, setLoading] = useState(false)

  const handleReset = async () => {
    setLoading(true)
    try {
      const res = await fetch('/api/demo/reset?seed=42', { method: 'POST' })
      const data = await res.json()
      setStatus(data.note)
      setActiveStep(1)
      setReport(null)
    } finally {
      setLoading(false)
    }
  }

  const handleRunComparison = async () => {
    setLoading(true)
    try {
      const res = await fetch('/api/demo/run-comparison?seed=42&total_steps=12', { method: 'POST' })
      const data = await res.json()
      setReport(data)
      setActiveStep(9)
      setStatus('Demo comparison complete using paired random seed 42.')
    } finally {
      setLoading(false)
    }
  }

  const downloadReport = () => {
    if (!report) return
    const blob = new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = 'fireguard_demo_evaluation_report.json'
    a.click()
    URL.revokeObjectURL(url)
  }

  return (
    <div className="space-y-6">
      <div className="rounded-xl border border-amber-700/50 bg-amber-950/20 p-5 flex flex-wrap items-center justify-between gap-4">
        <div>
          <span className="inline-block rounded bg-amber-500/20 px-2 py-0.5 text-[11px] font-semibold text-amber-300 mb-1">
            DEMO DATA — OFFLINE ILLUSTRATIVE SCENARIO
          </span>
          <h2 className="flex items-center gap-2 text-base font-bold text-white">
            <Compass className="h-5 w-5 text-amber-400" />
            Guided 9-Step Hackathon Demonstration
          </h2>
          <p className="text-xs text-slate-400">
            Nilgiris-inspired 64×64 terrain, wind-shift at T+50m, and paired-seed strategy comparison. Never overwrites uploaded real datasets.
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <button
            disabled={loading}
            onClick={handleReset}
            className="flex items-center gap-1.5 rounded-md border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700 disabled:opacity-50"
          >
            <RotateCcw className="h-3.5 w-3.5" /> Reset Demo
          </button>
          <button
            disabled={loading}
            onClick={handleRunComparison}
            className="flex items-center gap-1.5 rounded-md bg-orange-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-orange-500 disabled:opacity-50"
          >
            <Play className="h-3.5 w-3.5" /> Run Full Demo Comparison
          </button>
          {report && (
            <button
              onClick={downloadReport}
              className="flex items-center gap-1.5 rounded-md border border-emerald-700 bg-emerald-950/60 px-3 py-1.5 text-xs font-medium text-emerald-300 hover:bg-emerald-900/60"
            >
              <Download className="h-3.5 w-3.5" /> Export Report
            </button>
          )}
        </div>
      </div>

      {status && (
        <div className="rounded-lg border border-slate-800 bg-slate-900 px-4 py-2 text-xs text-slate-300">
          {status}
        </div>
      )}

      <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
        {DEMO_STEPS.map((s) => (
          <button
            key={s.step}
            onClick={() => setActiveStep(s.step)}
            className={`text-left rounded-lg border p-3.5 transition ${
              activeStep === s.step
                ? 'border-orange-500/60 bg-orange-500/10'
                : 'border-slate-800 bg-slate-900/60 hover:border-slate-700'
            }`}
          >
            <div className="flex items-center justify-between text-xs font-semibold text-white mb-1">
              <span>Step {s.step}: {s.title}</span>
              {activeStep > s.step && <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />}
            </div>
            <p className="text-[11px] text-slate-400">{s.desc}</p>
          </button>
        ))}
      </div>

      {report && (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-3 text-xs">
          {[report.strategy_a_no_intervention, report.strategy_b_baseline, report.strategy_c_optimised].map((s: any) => (
            <div key={s.strategy} className="rounded-lg border border-slate-800 bg-slate-950 p-4 space-y-1.5">
              <div className="font-bold text-white">{s.strategy}</div>
              <div>Objective J: <strong className="text-orange-400">{s.objective_J}</strong></div>
              <div>Burned Area: <strong>{s.summary.final_burned_ha} ha</strong></div>
              <div>Resource Used: <strong>{s.summary.total_resource_used}</strong></div>
              <div>Wind Shifts Detected: <strong>{s.wind_shift_events?.length ?? 0}</strong></div>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
