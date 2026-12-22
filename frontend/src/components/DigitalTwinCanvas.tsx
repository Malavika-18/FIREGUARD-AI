import React, { useEffect, useRef, useState } from 'react'

interface DigitalTwinCanvasProps {
  grid: (number | null)[][] | null
  layerName: string
  clockMin: number
  onCellClick?: (r: number, c: number) => void
  agents?: { unit_id: string; position: [number, number]; status: string }[]
}

export default function DigitalTwinCanvas({
  grid,
  layerName,
  clockMin,
  onCellClick,
  agents = [],
}: DigitalTwinCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const [hoverCoord, setHoverCoord] = useState<[number, number] | null>(null)

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas || !grid) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    const cellPx = 6
    const flat = grid.flat().filter((v): v is number => v !== null)
    const min = flat.length ? Math.min(...flat) : 0
    const max = flat.length ? Math.max(...flat) : 1
    const span = max - min || 1

    for (let r = 0; r < 64; r++) {
      for (let c = 0; c < 64; c++) {
        const val = grid[r]?.[c]
        if (val === null || val === undefined) {
          ctx.fillStyle = '#0f172a'
        } else if (layerName === 'fire_state') {
          if (val === 1) ctx.fillStyle = '#f97316' // BURNING
          else if (val === 2) ctx.fillStyle = '#7f1d1d' // BURNED
          else if (val === 3) ctx.fillStyle = '#0ea5e9' // SUPPRESSED
          else if (val === 4) ctx.fillStyle = '#334155' // NON_FUEL
          else ctx.fillStyle = '#064e3b' // UNBURNED
        } else {
          const t = (val - min) / span
          const hue = layerName.includes('risk') || layerName.includes('burn') ? 35 - t * 35 : 150 - t * 120
          ctx.fillStyle = `hsl(${hue}, 78%, ${18 + t * 52}%)`
        }
        ctx.fillRect(c * cellPx, r * cellPx, cellPx, cellPx)
      }
    }

    // Draw virtual firefighting units
    for (const a of agents) {
      const [ar, ac] = a.position
      ctx.fillStyle = '#38bdf8'
      ctx.beginPath()
      ctx.arc(ac * cellPx + cellPx / 2, ar * cellPx + cellPx / 2, 4, 0, Math.PI * 2)
      ctx.fill()
      ctx.strokeStyle = '#ffffff'
      ctx.lineWidth = 1
      ctx.stroke()
    }
  }, [grid, layerName, agents])

  const handleMouse = (e: React.MouseEvent<HTMLCanvasElement>, click: boolean) => {
    const rect = e.currentTarget.getBoundingClientRect()
    const c = Math.floor(((e.clientX - rect.left) / rect.width) * 64)
    const r = Math.floor(((e.clientY - rect.top) / rect.height) * 64)
    if (r >= 0 && r < 64 && c >= 0 && c < 64) {
      setHoverCoord([r, c])
      if (click && onCellClick) onCellClick(r, c)
    }
  }

  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between text-xs text-slate-400">
        <span>Layer: <strong className="text-slate-200">{layerName}</strong> • Scale: 100m/cell (6.4 km × 6.4 km)</span>
        <span>
          {hoverCoord ? `Cell (${hoverCoord[0]}, ${hoverCoord[1]})` : 'Click grid to ignite'} • T+{clockMin}m
        </span>
      </div>
      <div className="flex justify-center rounded-xl border border-slate-800 bg-slate-950 p-3">
        <canvas
          ref={canvasRef}
          width={384}
          height={384}
          onMouseMove={(e) => handleMouse(e, false)}
          onClick={(e) => handleMouse(e, true)}
          className="cursor-crosshair rounded border border-slate-800"
        />
      </div>
    </div>
  )
}
