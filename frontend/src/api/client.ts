export async function apiFetch<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(url, options)
  if (!res.ok) {
    let detail = res.statusText
    try {
      const err = await res.json()
      detail = err.detail || detail
    } catch {
      // ignore
    }
    throw new Error(detail)
  }
  return res.json() as Promise<T>
}

export const api = {
  health: () => apiFetch<{ status: string }>('/health'),
  listDatasets: () => apiFetch<any[]>('/api/datasets'),
  processDemo: (regionName = 'Nilgiris District, Tamil Nadu, India') =>
    apiFetch<any>('/api/datasets/process', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ region_name: regionName, use_demo_fallback: true }),
    }),
  getLayer: (layer: string) => apiFetch<{ layer: string; shape: number[]; data: (number | null)[][] }>(`/api/datasets/layers/${layer}`),
  createSim: (ignition_cells: [number, number][], random_seed: number, base_spread_prob = 0.32) =>
    apiFetch<{ sim_id: string; random_seed: number }>('/api/sim/create', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ignition_cells, random_seed, base_spread_prob }),
    }),
  stepSim: (simId: string) => apiFetch<any>(`/api/sim/${simId}/step`, { method: 'POST' }),
  resetSim: (simId: string) => apiFetch<any>(`/api/sim/${simId}/reset`, { method: 'POST' }),
  igniteCell: (simId: string, cells: [number, number][]) =>
    apiFetch<any>(`/api/sim/${simId}/ignite`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ cells }),
    }),
  ignitionRisk: (random_seed = 42) =>
    apiFetch<any>('/api/predict/ignition-risk', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ random_seed }),
    }),
  uncertainty: (ignition_cells: [number, number][], random_seed = 42, n_ensemble_runs = 8) =>
    apiFetch<any>('/api/predict/uncertainty', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ignition_cells, random_seed, n_ensemble_runs }),
    }),
  vulnerability: (ignition_cells: [number, number][], random_seed = 42) =>
    apiFetch<any>('/api/predict/vulnerability', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ignition_cells, random_seed }),
    }),
  compareStrategies: (payload: {
    ignition_cells: [number, number][]
    random_seed: number
    total_steps: number
    w1_burned_area: number
    w2_containment_time: number
    w3_resource_consumption: number
    w4_travel_distance: number
    w5_asset_exposure: number
  }) =>
    apiFetch<any>('/api/optimize/compare-strategies', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
}
