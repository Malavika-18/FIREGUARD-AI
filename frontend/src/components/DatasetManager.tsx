import React, { useEffect, useRef, useState } from 'react'
import {
  Upload,
  Download,
  Play,
  AlertTriangle,
  CheckCircle2,
  Globe,
  Layers,
  RefreshCw,
} from 'lucide-react'

interface QualityIssue {
  severity: 'error' | 'warning' | 'info'
  code: string
  message: string
  affected_records: number
}

interface DatasetEntry {
  metadata: {
    dataset_id: string
    name: string
    source: string
    source_type: string
    layer_type: string
    file_format: string
    crs: string | null
    native_resolution_m: number | null
    spatial_extent_wgs84: [number, number, number, number] | null
    record_count: number
    processing_status: string
    created_at: string
  }
  quality_report: {
    status: string
    total_records: number
    valid_records: number
    duplicate_records: number
    missing_value_count: number
    invalid_coordinate_count: number
    issues: QualityIssue[]
  }
}

const LAYER_OPTIONS = [
  'elevation',
  'slope',
  'aspect',
  'vegetation',
  'fuel_moisture',
  'historical_fire',
]

export default function DatasetManager() {
  const [datasets, setDatasets] = useState<DatasetEntry[]>([])
  const [selectedIds, setSelectedIds] = useState<string[]>([])
  const [layerType, setLayerType] = useState('elevation')
  const [latCol, setLatCol] = useState('latitude')
  const [lonCol, setLonCol] = useState('longitude')
  const [regionName, setRegionName] = useState('Nilgiris District, Tamil Nadu, India')
  const [bounds, setBounds] = useState({
    minLon: 76.66,
    minLat: 11.38,
    maxLon: 76.7185,
    maxLat: 11.4378,
  })
  const [targetCrs, setTargetCrs] = useState('EPSG:32643')
  const [statusMsg, setStatusMsg] = useState<string | null>(null)
  const [isProcessing, setIsProcessing] = useState(false)
  const [previewLayer, setPreviewLayer] = useState('elevation')
  const [dragActive, setDragActive] = useState(false)
  const canvasRef = useRef<HTMLCanvasElement | null>(null)

  const fetchDatasets = async () => {
    try {
      const res = await fetch('/api/datasets')
      if (res.ok) {
        const data = await res.json()
        setDatasets(data)
      }
    } catch {
      // Backend may not be running yet
    }
  }

  useEffect(() => {
    fetchDatasets()
  }, [])

  const handleUpload = async (file: File) => {
    const form = new FormData()
    form.append('file', file)
    form.append('layer_type', layerType)
    form.append('source', 'user_upload')
    form.append('lat_col', latCol)
    form.append('lon_col', lonCol)

    setStatusMsg(`Uploading ${file.name}...`)
    const res = await fetch('/api/datasets/upload', { method: 'POST', body: form })
    if (res.ok) {
      const entry = await res.json()
      setStatusMsg(`Uploaded ${file.name} (${entry.quality_report.status})`)
      await fetchDatasets()
    } else {
      const err = await res.json()
      setStatusMsg(`Upload failed: ${err.detail || res.statusText}`)
    }
  }

  const handleProcess = async (useDemo: boolean) => {
    setIsProcessing(true)
    setStatusMsg(useDemo ? 'Generating illustrative 64×64 demo bundle...' : 'Processing selected datasets...')
    try {
      const res = await fetch('/api/datasets/process', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          region_name: regionName,
          bounds_wgs84: [bounds.minLon, bounds.minLat, bounds.maxLon, bounds.maxLat],
          target_crs: targetCrs,
          dataset_ids: selectedIds,
          use_demo_fallback: useDemo,
        }),
      })
      const data = await res.json()
      setStatusMsg(`Processing complete: ${data.status}`)
      await loadLayerPreview(previewLayer)
    } catch (e) {
      setStatusMsg(`Processing error: ${String(e)}`)
    } finally {
      setIsProcessing(false)
    }
  }

  const loadLayerPreview = async (layer: string) => {
    setPreviewLayer(layer)
    try {
      const res = await fetch(`/api/datasets/layers/${layer}`)
      if (!res.ok) return
      const json = await res.json()
      const grid: (number | null)[][] = json.data
      const canvas = canvasRef.current
      if (!canvas) return
      const ctx = canvas.getContext('2d')
      if (!ctx) return

      const flat = grid.flat().filter((v): v is number => v !== null)
      const min = flat.length ? Math.min(...flat) : 0
      const max = flat.length ? Math.max(...flat) : 1
      const span = max - min || 1

      for (let r = 0; r < 64; r++) {
        for (let c = 0; c < 64; c++) {
          const val = grid[r]?.[c]
          if (val === null || val === undefined) {
            ctx.fillStyle = '#1e293b'
          } else {
            const t = (val - min) / span
            const hue = layer === 'historical_fire' ? 15 : 140 - t * 120
            const light = 20 + t * 55
            ctx.fillStyle = `hsl(${hue}, 80%, ${light}%)`
          }
          ctx.fillRect(c * 4, r * 4, 4, 4)
        }
      }
    } catch {
      // Ignore if not processed yet
    }
  }

  return (
    <div className="space-y-6">
      {statusMsg && (
        <div className="rounded-lg border border-slate-700 bg-slate-900 px-4 py-2.5 text-sm text-slate-200">
          {statusMsg}
        </div>
      )}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        {/* Upload & Column Mapping */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 space-y-4">
          <h2 className="flex items-center gap-2 text-sm font-semibold uppercase tracking-wider text-slate-300">
            <Upload className="h-4 w-4 text-orange-400" />
            Dataset Upload
          </h2>

          <div className="grid grid-cols-2 gap-3 text-xs">
            <label className="space-y-1">
              <span className="text-slate-400">Layer Type</span>
              <select
                value={layerType}
                onChange={(e) => setLayerType(e.target.value)}
                className="w-full rounded-md border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-slate-200"
              >
                <option value="elevation">Elevation (DEM GeoTIFF)</option>
                <option value="landcover">Land Cover (WorldCover GeoTIFF)</option>
                <option value="active_fire">Active Fire (FIRMS CSV)</option>
                <option value="weather">Weather (POWER CSV / ERA5 NC)</option>
                <option value="burned_area">Burned Area (MODIS)</option>
              </select>
            </label>
            <label className="space-y-1">
              <span className="text-slate-400">CSV Lat / Lon Columns</span>
              <div className="flex gap-1">
                <input
                  value={latCol}
                  onChange={(e) => setLatCol(e.target.value)}
                  className="w-1/2 rounded-md border border-slate-700 bg-slate-950 px-2 py-1.5 text-slate-200"
                  placeholder="latitude"
                />
                <input
                  value={lonCol}
                  onChange={(e) => setLonCol(e.target.value)}
                  className="w-1/2 rounded-md border border-slate-700 bg-slate-950 px-2 py-1.5 text-slate-200"
                  placeholder="longitude"
                />
              </div>
            </label>
          </div>

          <div
            onDragOver={(e) => {
              e.preventDefault()
              setDragActive(true)
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={(e) => {
              e.preventDefault()
              setDragActive(false)
              const f = e.dataTransfer.files?.[0]
              if (f) handleUpload(f)
            }}
            className={`flex flex-col items-center justify-center rounded-lg border-2 border-dashed p-6 text-center transition ${
              dragActive ? 'border-orange-400 bg-orange-500/10' : 'border-slate-700 bg-slate-950/60'
            }`}
          >
            <Upload className="mb-2 h-6 w-6 text-slate-400" />
            <p className="text-xs text-slate-300">Drag &amp; drop CSV, GeoTIFF, NetCDF, GeoJSON, or ZIP</p>
            <label className="mt-3 cursor-pointer rounded-md bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700">
              Browse File
              <input
                type="file"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0]
                  if (f) handleUpload(f)
                }}
              />
            </label>
          </div>
        </div>

        {/* Region & CRS Configuration */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 space-y-4">
          <h2 className="flex items-center gap-2 text-sm font-semibold uppercase tracking-wider text-slate-300">
            <Globe className="h-4 w-4 text-emerald-400" />
            Study Region &amp; CRS
          </h2>

          <div className="space-y-3 text-xs">
            <label className="block space-y-1">
              <span className="text-slate-400">Region Name</span>
              <input
                value={regionName}
                onChange={(e) => setRegionName(e.target.value)}
                className="w-full rounded-md border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-slate-200"
              />
            </label>
            <div className="grid grid-cols-2 gap-2">
              <label className="space-y-1">
                <span className="text-slate-400">Min Lon / Lat</span>
                <div className="flex gap-1">
                  <input
                    type="number"
                    step="0.001"
                    value={bounds.minLon}
                    onChange={(e) => setBounds({ ...bounds, minLon: parseFloat(e.target.value) })}
                    className="w-1/2 rounded-md border border-slate-700 bg-slate-950 px-2 py-1 text-slate-200"
                  />
                  <input
                    type="number"
                    step="0.001"
                    value={bounds.minLat}
                    onChange={(e) => setBounds({ ...bounds, minLat: parseFloat(e.target.value) })}
                    className="w-1/2 rounded-md border border-slate-700 bg-slate-950 px-2 py-1 text-slate-200"
                  />
                </div>
              </label>
              <label className="space-y-1">
                <span className="text-slate-400">Max Lon / Lat</span>
                <div className="flex gap-1">
                  <input
                    type="number"
                    step="0.001"
                    value={bounds.maxLon}
                    onChange={(e) => setBounds({ ...bounds, maxLon: parseFloat(e.target.value) })}
                    className="w-1/2 rounded-md border border-slate-700 bg-slate-950 px-2 py-1 text-slate-200"
                  />
                  <input
                    type="number"
                    step="0.001"
                    value={bounds.maxLat}
                    onChange={(e) => setBounds({ ...bounds, maxLat: parseFloat(e.target.value) })}
                    className="w-1/2 rounded-md border border-slate-700 bg-slate-950 px-2 py-1 text-slate-200"
                  />
                </div>
              </label>
            </div>
            <label className="block space-y-1">
              <span className="text-slate-400">Target Projected CRS</span>
              <input
                value={targetCrs}
                onChange={(e) => setTargetCrs(e.target.value)}
                className="w-full rounded-md border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-slate-200"
              />
            </label>
          </div>

          <div className="flex flex-wrap gap-2 pt-1">
            <button
              disabled={isProcessing}
              onClick={() => handleProcess(false)}
              className="flex items-center gap-1.5 rounded-md bg-orange-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-orange-500 disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5" />
              Process Selected
            </button>
            <button
              disabled={isProcessing}
              onClick={() => handleProcess(true)}
              className="flex items-center gap-1.5 rounded-md border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700 disabled:opacity-50"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              Illustrative Demo Bundle
            </button>
            <a
              href="/api/datasets/download-bundle"
              className="flex items-center gap-1.5 rounded-md border border-emerald-700/60 bg-emerald-950/50 px-3 py-1.5 text-xs font-medium text-emerald-300 hover:bg-emerald-900/50"
            >
              <Download className="h-3.5 w-3.5" />
              Download ZIP
            </a>
          </div>
        </div>

        {/* 64x64 Layer Preview */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="flex items-center gap-2 text-sm font-semibold uppercase tracking-wider text-slate-300">
              <Layers className="h-4 w-4 text-sky-400" />
              64 × 64 Layer Preview
            </h2>
            <select
              value={previewLayer}
              onChange={(e) => loadLayerPreview(e.target.value)}
              className="rounded-md border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-slate-200"
            >
              {LAYER_OPTIONS.map((l) => (
                <option key={l} value={l}>
                  {l}
                </option>
              ))}
            </select>
          </div>
          <div className="flex justify-center rounded-lg border border-slate-800 bg-slate-950 p-3">
            <canvas ref={canvasRef} width={256} height={256} className="rounded border border-slate-800" />
          </div>
        </div>
      </div>

      {/* Dataset Inventory & Quality Report */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
        <h2 className="mb-3 text-sm font-semibold uppercase tracking-wider text-slate-300">
          Uploaded Datasets &amp; Data Quality Reports
        </h2>
        {datasets.length === 0 ? (
          <p className="text-xs text-slate-400">
            No datasets uploaded yet. Upload real GeoTIFF/CSV/NetCDF files above or click &ldquo;Illustrative Demo Bundle&rdquo;.
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 text-slate-400">
                <tr>
                  <th className="py-2 pr-3">Select</th>
                  <th className="py-2 pr-3">Name</th>
                  <th className="py-2 pr-3">Layer</th>
                  <th className="py-2 pr-3">CRS</th>
                  <th className="py-2 pr-3">Records</th>
                  <th className="py-2 pr-3">Quality</th>
                  <th className="py-2">Issues</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {datasets.map((d) => {
                  const id = d.metadata.dataset_id
                  const checked = selectedIds.includes(id)
                  return (
                    <tr key={id}>
                      <td className="py-2 pr-3">
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={(e) =>
                            setSelectedIds(
                              e.target.checked ? [...selectedIds, id] : selectedIds.filter((x) => x !== id),
                            )
                          }
                        />
                      </td>
                      <td className="py-2 pr-3 font-medium text-slate-200">{d.metadata.name}</td>
                      <td className="py-2 pr-3 text-slate-300">{d.metadata.layer_type}</td>
                      <td className="py-2 pr-3 text-slate-400">{d.metadata.crs || '—'}</td>
                      <td className="py-2 pr-3 text-slate-300">{d.metadata.record_count}</td>
                      <td className="py-2 pr-3">
                        {d.quality_report.status === 'passed' ? (
                          <span className="inline-flex items-center gap-1 text-emerald-400">
                            <CheckCircle2 className="h-3.5 w-3.5" /> passed
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-1 text-amber-400">
                            <AlertTriangle className="h-3.5 w-3.5" /> {d.quality_report.status}
                          </span>
                        )}
                      </td>
                      <td className="py-2 text-slate-400">
                        {d.quality_report.issues.length === 0
                          ? 'None'
                          : d.quality_report.issues.map((i) => i.message).join('; ')}
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  )
}
