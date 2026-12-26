import { Fragment, useCallback, useEffect, useMemo, useState, type FormEvent } from 'react'

const API_BASE = import.meta.env.VITE_API_URL ?? 'http://127.0.0.1:8000'

type ModelVersion = {
  name: string
  version: string
  run_id: string
  accuracy: number | null
  alias: string[]
}

type TrainResult = {
  accuracy: number
  trained_samples: number
  run_id: string
  model_version: string
}

type PredictResult = {
  prediction: number
  classes: number[]
  probabilities: number[]
  model_name: string
  model_version: string
  tree_votes: number[]
  feature_importances: number[]
}

type DriftFeature = {
  feature_index: number
  psi: number
  ks_statistic: number
  ks_p_value: number
}

type DriftResult = {
  model_name: string
  model_version: string
  prediction_samples: number
  features: DriftFeature[]
}

type LatencySample = {
  created_at: string
  latency_ms: number
}

type LatencyResult = {
  model_name: string
  model_version: string
  samples: LatencySample[]
}

type RiskCard = {
  model_name: string
  model_version: string
  intended_use: string
  limitations: string
  training_data: string
  metrics: { accuracy: number; test_samples: number }
  created_at: string
  updated_at: string
}

type SearchResult = {
  source: string
  content: string
  similarity: number
}

// Results scoring below this are usually unrelated to the question.
const MIN_SIMILARITY = 0.13

const featureNames = [
  'Mean radius', 'Mean texture', 'Mean perimeter', 'Mean area',
  'Mean smoothness', 'Mean compactness', 'Mean concavity',
  'Mean concave points', 'Mean symmetry', 'Mean fractal dimension',
  'Radius error', 'Texture error', 'Perimeter error', 'Area error',
  'Smoothness error', 'Compactness error', 'Concavity error',
  'Concave points error', 'Symmetry error', 'Fractal dimension error',
  'Worst radius', 'Worst texture', 'Worst perimeter', 'Worst area',
  'Worst smoothness', 'Worst compactness', 'Worst concavity',
  'Worst concave points', 'Worst symmetry', 'Worst fractal dimension',
]

const sampleFeatures = [
  17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471, 0.2419, 0.07871,
  1.095, 0.9053, 8.589, 153.4, 0.006399, 0.04904, 0.05373, 0.01587, 0.03003, 0.006193,
  25.38, 17.33, 184.6, 2019.0, 0.1622, 0.6656, 0.7119, 0.2654, 0.4601, 0.1189,
]

async function apiRequest<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(API_BASE + path, init)
  const payload = await response.json().catch(() => null) as { detail?: unknown } | null

  if (!response.ok) {
    const detail = typeof payload?.detail === 'string' ? payload.detail : 'Request failed'
    throw new Error(detail + ' (HTTP ' + response.status + ')')
  }

  return payload as T
}

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : 'An unexpected error occurred'
}

function App() {
  const [models, setModels] = useState<ModelVersion[]>([])
  const [apiOnline, setApiOnline] = useState(false)
  const [loadingModels, setLoadingModels] = useState(false)
  const [busyAction, setBusyAction] = useState('')
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [nTrees, setNTrees] = useState(5)
  const [maxDepth, setMaxDepth] = useState(10)
  const [nFeatures, setNFeatures] = useState(5)
  const [adminKey, setAdminKey] = useState('')
  const [trainResult, setTrainResult] = useState<TrainResult | null>(null)
  const [featureText, setFeatureText] = useState(sampleFeatures.join(', '))
  const [prediction, setPrediction] = useState<PredictResult | null>(null)
  const [drift, setDrift] = useState<DriftResult | null>(null)
  const [driftLoading, setDriftLoading] = useState(false)
  const [driftError, setDriftError] = useState('')
  const [latencyData, setLatencyData] = useState<LatencyResult | null>(null)
  const [latencyLoading, setLatencyLoading] = useState(false)
  const [latencyError, setLatencyError] = useState('')
  const [openCardVersion, setOpenCardVersion] = useState('')
  const [riskCard, setRiskCard] = useState<RiskCard | null>(null)
  const [riskCardError, setRiskCardError] = useState('')
  const [searchText, setSearchText] = useState('')
  const [searchResults, setSearchResults] = useState<SearchResult[] | null>(null)
  const [searchLoading, setSearchLoading] = useState(false)
  const [searchError, setSearchError] = useState('')

  const refreshModels = useCallback(async () => {
    setLoadingModels(true)
    try {
      const result = await apiRequest<ModelVersion[]>('/models')
      setModels(result)
      setApiOnline(true)
      setError('')
    } catch (caught) {
      setApiOnline(false)
      setError(errorText(caught))
    } finally {
      setLoadingModels(false)
    }
  }, [])

  useEffect(() => {
    void refreshModels()
  }, [refreshModels])

  const productionModel = models.find((model) => model.alias.includes('production'))
  const latestModel = models[0]

  const refreshDrift = useCallback(async () => {
    if (!productionModel) {
      setDrift(null)
      setDriftError('')
      return
    }

    setDriftLoading(true)
    setDriftError('')
    const query = new URLSearchParams({
      model_name: productionModel.name,
      model_version: productionModel.version,
      limit: '100',
    })

    try {
      const result = await apiRequest<DriftResult>('/monitoring/drift?' + query.toString())
      setDrift(result)
    } catch (caught) {
      setDrift(null)
      setDriftError(errorText(caught))
    } finally {
      setDriftLoading(false)
    }
  }, [productionModel])

  const refreshLatency = useCallback(async () => {
    if (!productionModel) {
      setLatencyData(null)
      setLatencyError('')
      return
    }

    setLatencyLoading(true)
    setLatencyError('')
    const query = new URLSearchParams({
      model_name: productionModel.name,
      model_version: productionModel.version,
      limit: '20',
    })

    try {
      const result = await apiRequest<LatencyResult>('/monitoring/latency?' + query.toString())
      setLatencyData(result)
    } catch (caught) {
      setLatencyData(null)
      setLatencyError(errorText(caught))
    } finally {
      setLatencyLoading(false)
    }
  }, [productionModel])

  useEffect(() => {
    void refreshDrift()
    void refreshLatency()
  }, [refreshDrift, refreshLatency])

  const rankedFeatures = useMemo(() => {
    if (!prediction) return []
    return prediction.feature_importances
      .map((score, index) => ({ name: featureNames[index] ?? 'Feature ' + (index + 1), score, index }))
      .sort((a, b) => b.score - a.score)
      .slice(0, 8)
  }, [prediction])

  async function handleTrain(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setBusyAction('training')
    setError('')
    setNotice('')
    setPrediction(null)
    try {
      const result = await apiRequest<TrainResult>('/models/train', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-API-Key': adminKey },
        body: JSON.stringify({ n_trees: nTrees, max_depth: maxDepth, n_features: nFeatures }),
      })
      setTrainResult(result)
      setNotice('Training finished. Version ' + result.model_version + ' is registered and ready for review.')
      await refreshModels()
    } catch (caught) {
      setError(errorText(caught))
    } finally {
      setBusyAction('')
    }
  }

  async function handlePromote(version: string) {
    setBusyAction('promoting-' + version)
    setError('')
    setNotice('')
    try {
      await apiRequest<{ alias: string; version: string }>('/models/' + version + '/promote', {
        method: 'POST',
        headers: { 'X-API-Key': adminKey },
      })
      setNotice('Version ' + version + ' now has the production alias.')
      await refreshModels()
    } catch (caught) {
      setError(errorText(caught))
    } finally {
      setBusyAction('')
    }
  }

  async function handleShowRiskCard(version: string) {
    setRiskCard(null)
    setRiskCardError('')
    if (openCardVersion === version) {
      setOpenCardVersion('')
      return
    }

    setOpenCardVersion(version)
    try {
      setRiskCard(await apiRequest<RiskCard>('/models/' + version + '/risk-card'))
    } catch (caught) {
      setRiskCardError(errorText(caught))
    }
  }

  async function handleSearch(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const question = searchText.trim()
    if (!question) return

    setSearchLoading(true)
    setSearchError('')
    setSearchResults(null)
    try {
      const query = new URLSearchParams({ q: question })
      const results = await apiRequest<SearchResult[]>('/search?' + query.toString())
      setSearchResults(results.filter((result) => result.similarity >= MIN_SIMILARITY))
    } catch (caught) {
      setSearchError(errorText(caught))
    } finally {
      setSearchLoading(false)
    }
  }

  async function handlePredict(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setError('')
    setNotice('')
    setPrediction(null)

    const values = featureText.trim().split(/[\s,]+/).filter(Boolean).map(Number)
    if (values.length !== 30 || values.some((value) => !Number.isFinite(value))) {
      setError('Enter exactly 30 finite numbers, separated by commas or spaces.')
      return
    }

    setBusyAction('predicting')
    try {
      const result = await apiRequest<PredictResult>('/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ features: values }),
      })
      setPrediction(result)
      void refreshDrift()
      void refreshLatency()
    } catch (caught) {
      setError(errorText(caught))
    } finally {
      setBusyAction('')
    }
  }

  const latencySamples = latencyData?.samples ?? []
  const maxLatency = Math.max(1, ...latencySamples.map((sample) => sample.latency_ms))
  const topDriftFeatures = drift
    ? [...drift.features].sort((a, b) => b.psi - a.psi).slice(0, 8)
    : []

  const voteCounts = prediction
    ? prediction.classes.map((label) => ({
        label,
        count: prediction.tree_votes.filter((vote) => vote === label).length,
      }))
    : []

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <header className="border-b border-white/10 bg-slate-950/90">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-5 py-4 sm:px-8">
          <a href="#" className="flex items-center gap-3 no-underline">
            <span className="grid size-10 place-items-center rounded-xl bg-violet-500 font-black text-white">RF</span>
            <span>
              <span className="block text-sm font-semibold tracking-wide text-white">MODEL CONTROL</span>
              <span className="block text-xs text-slate-400">AI / MLOps developer portal</span>
            </span>
          </a>
          <div className="flex items-center gap-3">
            <span className={'inline-flex items-center gap-2 rounded-full border px-3 py-1.5 text-xs font-medium ' + (apiOnline ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300' : 'border-amber-500/30 bg-amber-500/10 text-amber-200')}>
              <span className={'size-2 rounded-full ' + (apiOnline ? 'bg-emerald-400' : 'bg-amber-300')} />
              {apiOnline ? 'API connected' : 'API unavailable'}
            </span>
            <button
              type="button"
              onClick={() => void refreshModels()}
              disabled={loadingModels}
              className="rounded-lg border border-white/10 px-3 py-2 text-sm text-slate-300 transition hover:bg-white/5 disabled:opacity-50"
            >
              {loadingModels ? 'Refreshing…' : 'Refresh'}
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-5 py-8 sm:px-8">
        <div className="mb-8 flex flex-col justify-between gap-4 md:flex-row md:items-end">
          <div>
            <p className="mb-2 text-xs font-semibold uppercase tracking-[0.22em] text-violet-300">Random Forest Workspace</p>
            <h1 className="text-3xl font-semibold tracking-tight text-white sm:text-4xl">Model operations</h1>
            <p className="mt-2 max-w-2xl text-sm text-slate-400">Train candidate models, review registered versions, and inspect how the production forest voted.</p>
          </div>
          <nav className="flex gap-2 text-sm">
            <a className="rounded-lg px-3 py-2 text-slate-300 hover:bg-white/5" href="#training">Training</a>
            <a className="rounded-lg px-3 py-2 text-slate-300 hover:bg-white/5" href="#registry">Registry</a>
            <a className="rounded-lg px-3 py-2 text-slate-300 hover:bg-white/5" href="#search">Search</a>
            <a className="rounded-lg px-3 py-2 text-slate-300 hover:bg-white/5" href="#prediction">Prediction</a>
            <a className="rounded-lg px-3 py-2 text-slate-300 hover:bg-white/5" href="#monitoring">Monitoring</a>
          </nav>
        </div>

        {error && (
          <div role="alert" className="mb-5 rounded-xl border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
            {error}
          </div>
        )}
        {notice && (
          <div role="status" className="mb-5 rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-4 py-3 text-sm text-emerald-200">
            {notice}
          </div>
        )}

        <section className="mb-8 grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
          <div className="rounded-2xl border border-white/10 bg-slate-900/70 p-5">
            <p className="text-sm text-slate-400">Registered versions</p>
            <p className="mt-3 text-3xl font-semibold text-white">{models.length}</p>
            <p className="mt-1 text-xs text-slate-500">in MLflow Model Registry</p>
          </div>
          <div className="rounded-2xl border border-white/10 bg-slate-900/70 p-5">
            <p className="text-sm text-slate-400">Production version</p>
            <p className="mt-3 text-3xl font-semibold text-white">{productionModel ? 'v' + productionModel.version : '—'}</p>
            <p className="mt-1 text-xs text-slate-500">{productionModel ? 'Serving predictions' : 'Promote a version to begin'}</p>
          </div>
          <div className="rounded-2xl border border-white/10 bg-slate-900/70 p-5">
            <p className="text-sm text-slate-400">Latest accuracy</p>
            <p className="mt-3 text-3xl font-semibold text-white">{latestModel?.accuracy == null ? '—' : (latestModel.accuracy * 100).toFixed(1) + '%'}</p>
            <p className="mt-1 text-xs text-slate-500">{latestModel ? 'Version ' + latestModel.version : 'Train a model to populate'}</p>
          </div>
          <div className="rounded-2xl border border-white/10 bg-slate-900/70 p-5">
            <p className="text-sm text-slate-400">Last training</p>
            <p className="mt-3 truncate text-lg font-semibold text-white">{trainResult ? 'Version ' + trainResult.model_version : 'Ready'}</p>
            <p className="mt-1 text-xs text-slate-500">{trainResult ? trainResult.trained_samples + ' training samples' : 'Create a candidate version'}</p>
          </div>
        </section>

        <section id="monitoring" className="mb-8 grid gap-6 xl:grid-cols-2">
          <div className="rounded-2xl border border-white/10 bg-slate-900/70 p-6">
            <div className="flex items-end justify-between gap-3">
              <div>
                <p className="text-xs font-semibold uppercase tracking-[0.18em] text-cyan-300">Feature monitoring</p>
                <h2 className="mt-2 text-xl font-semibold text-white">Drift by feature</h2>
                <p className="mt-1 text-sm text-slate-400">
                  {drift ? drift.model_name + ' ? version ' + drift.model_version : 'Compare recent inputs with the training baseline.'}
                </p>
              </div>
              <button
                type="button"
                onClick={() => void refreshDrift()}
                disabled={driftLoading || !productionModel}
                className="rounded-lg border border-white/10 px-3 py-2 text-xs text-slate-300 hover:bg-white/5 disabled:opacity-50"
              >
                {driftLoading ? 'Loading...' : 'Refresh'}
              </button>
            </div>
            {driftError && <p role="status" className="mt-4 text-sm text-amber-200">{driftError}</p>}
            {drift && (
              <>
                <p className="mt-4 text-xs text-slate-500">
                  Compared {drift.prediction_samples} recent prediction{drift.prediction_samples === 1 ? '' : 's'} ? showing highest PSI scores
                </p>
                <div className="mt-4 space-y-3">
                  {topDriftFeatures.map((feature) => (
                    <div key={feature.feature_index}>
                      <div className="mb-1 flex justify-between gap-3 text-xs">
                        <span className="text-slate-300">{featureNames[feature.feature_index] ?? 'Feature ' + (feature.feature_index + 1)}</span>
                        <span className="shrink-0 font-mono text-slate-400">
                          PSI {feature.psi.toFixed(3)} ? KS p {feature.ks_p_value.toExponential(1)}
                        </span>
                      </div>
                      <div className="h-2 overflow-hidden rounded-full bg-slate-800">
                        <div
                          className="h-full rounded-full bg-cyan-400"
                          style={{ width: Math.min(100, feature.psi * 10) + '%' }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              </>
            )}
            {!drift && !driftLoading && !driftError && (
              <p className="mt-5 text-sm text-slate-500">Promote a model and log predictions to see feature drift.</p>
            )}
          </div>

          <div className="rounded-2xl border border-white/10 bg-slate-900/70 p-6">
            <div className="flex items-start justify-between gap-3">
              <div>
                <p className="text-xs font-semibold uppercase tracking-[0.18em] text-amber-300">Request monitoring</p>
                <h2 className="mt-2 text-xl font-semibold text-white">Recorded inference latency</h2>
                <p className="mt-1 text-sm text-slate-400">
                  {latencyData ? latencyData.model_name + ' | version ' + latencyData.model_version : 'Measured by the backend and read from PostgreSQL.'}
                </p>
              </div>
              <button
                type="button"
                onClick={() => void refreshLatency()}
                disabled={latencyLoading || !productionModel}
                className="rounded-lg border border-white/10 px-3 py-2 text-xs text-slate-300 hover:bg-white/5 disabled:opacity-50"
              >
                {latencyLoading ? 'Loading...' : 'Refresh'}
              </button>
            </div>
            {latencyError && <p role="status" className="mt-4 text-sm text-amber-200">{latencyError}</p>}
            {latencySamples.length > 0 ? (
              <div className="mt-5 space-y-3">
                {latencySamples.map((sample, index) => (
                  <div key={sample.created_at + index} className="grid grid-cols-[4rem_1fr_5rem] items-center gap-3 text-xs">
                    <span className="text-slate-500">{new Date(sample.created_at).toLocaleTimeString()}</span>
                    <div className="h-2 overflow-hidden rounded-full bg-slate-800">
                      <div
                        className="h-full rounded-full bg-amber-400"
                        style={{ width: Math.max(2, sample.latency_ms / maxLatency * 100) + '%' }}
                      />
                    </div>
                    <span className="text-right font-mono text-slate-300">{sample.latency_ms.toFixed(1)} ms</span>
                  </div>
                ))}
              </div>
            ) : (
              !latencyError && !latencyLoading && (
                <p className="mt-5 text-sm text-slate-500">Promote a model and log predictions to chart stored latency.</p>
              )
            )}
          </div>
        </section>

        <section id="training" className="mb-8 grid gap-6 xl:grid-cols-[0.9fr_1.1fr]">
          <div className="rounded-2xl border border-white/10 bg-slate-900/70 p-6">
            <div className="mb-5">
              <p className="text-xs font-semibold uppercase tracking-[0.18em] text-violet-300">Candidate model</p>
              <h2 className="mt-2 text-xl font-semibold text-white">Train a new version</h2>
              <p className="mt-1 text-sm text-slate-400">Adjust the forest settings, then send them to the training API.</p>
            </div>
            <form onSubmit={handleTrain} className="space-y-5">
              <label className="block">
                <span className="mb-2 flex justify-between text-sm text-slate-300"><span>Trees</span><strong className="text-white">{nTrees}</strong></span>
                <input className="w-full accent-violet-400" type="range" min="1" max="20" value={nTrees} onChange={(event) => setNTrees(Number(event.target.value))} />
                <span className="mt-1 flex justify-between text-xs text-slate-500"><span>1</span><span>20</span></span>
              </label>
              <label className="block">
                <span className="mb-2 flex justify-between text-sm text-slate-300"><span>Maximum depth</span><strong className="text-white">{maxDepth}</strong></span>
                <input className="w-full accent-violet-400" type="range" min="1" max="20" value={maxDepth} onChange={(event) => setMaxDepth(Number(event.target.value))} />
                <span className="mt-1 flex justify-between text-xs text-slate-500"><span>1</span><span>20</span></span>
              </label>
              <label className="block">
                <span className="mb-2 flex justify-between text-sm text-slate-300"><span>Features per split</span><strong className="text-white">{nFeatures}</strong></span>
                <input className="w-full accent-violet-400" type="range" min="1" max="30" value={nFeatures} onChange={(event) => setNFeatures(Number(event.target.value))} />
                <span className="mt-1 flex justify-between text-xs text-slate-500"><span>1</span><span>30</span></span>
              </label>
              <label className="block">
                <span className="mb-2 block text-sm text-slate-300">Admin API key</span>
                <input
                  type="password"
                  value={adminKey}
                  onChange={(event) => setAdminKey(event.target.value)}
                  placeholder="Required to train and promote"
                  className="w-full rounded-lg border border-white/10 bg-slate-950 px-3 py-2 text-sm text-white"
                />
              </label>
              <button type="submit" disabled={busyAction !== '' || !apiOnline} className="w-full rounded-xl bg-violet-500 px-4 py-3 text-sm font-semibold text-white transition hover:bg-violet-400 disabled:cursor-not-allowed disabled:opacity-50">
                {busyAction === 'training' ? 'Training model…' : 'Train candidate'}
              </button>
            </form>
          </div>

          <div id="registry" className="rounded-2xl border border-white/10 bg-slate-900/70 p-6">
            <div className="mb-5 flex items-end justify-between gap-4">
              <div>
                <p className="text-xs font-semibold uppercase tracking-[0.18em] text-cyan-300">MLflow registry</p>
                <h2 className="mt-2 text-xl font-semibold text-white">Model versions</h2>
              </div>
              <span className="text-xs text-slate-500">{models.length} version{models.length === 1 ? '' : 's'}</span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[620px] text-left text-sm">
                <thead className="border-b border-white/10 text-xs uppercase tracking-wide text-slate-500">
                  <tr>
                    <th className="px-3 py-3 font-medium">Model / version</th>
                    <th className="px-3 py-3 font-medium">Accuracy</th>
                    <th className="px-3 py-3 font-medium">Alias</th>
                    <th className="px-3 py-3 font-medium">Run</th>
                    <th className="px-3 py-3 font-medium text-right">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/5">
                  {models.map((model) => {
                    const active = model.alias.includes('production')
                    const promoting = busyAction === 'promoting-' + model.version
                    return (
                      <Fragment key={model.version}>
                      <tr className="text-slate-300">
                        <td className="px-3 py-3">
                          <span className="block font-semibold text-white">{model.name}</span>
                          <span className="text-xs text-slate-500">v{model.version}</span>
                        </td>
                        <td className="px-3 py-3">{model.accuracy == null ? '—' : (model.accuracy * 100).toFixed(1) + '%'}</td>
                        <td className="px-3 py-3">
                          {active
                            ? <span className="rounded-full bg-emerald-500/15 px-2.5 py-1 text-xs font-medium text-emerald-300">production</span>
                            : <span className="text-slate-600">—</span>}
                        </td>
                        <td className="px-3 py-3 font-mono text-xs text-slate-500">{model.run_id.slice(0, 8)}</td>
                        <td className="whitespace-nowrap px-3 py-3 text-right">
                          <button type="button" onClick={() => void handleShowRiskCard(model.version)} className="mr-2 rounded-lg border border-white/10 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:bg-white/5">
                            {openCardVersion === model.version ? 'Hide card' : 'Risk card'}
                          </button>
                          <button type="button" disabled={active || busyAction !== ''} onClick={() => void handlePromote(model.version)} className="rounded-lg border border-white/10 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:border-violet-400/50 hover:bg-violet-500/10 disabled:cursor-not-allowed disabled:opacity-40">
                            {promoting ? 'Promoting…' : active ? 'Active' : 'Promote'}
                          </button>
                        </td>
                      </tr>
                      {openCardVersion === model.version && (
                        <tr>
                          <td colSpan={5} className="px-3 pb-4 pt-1">
                            {riskCard?.model_version === model.version ? (
                              <div className="rounded-xl border border-violet-400/30 bg-slate-950/70 p-4 text-sm">
                                <h3 className="font-semibold text-white">Risk card · v{riskCard.model_version}</h3>
                                <dl className="mt-4 space-y-3">
                                  <div>
                                    <dt className="text-xs uppercase tracking-wide text-slate-500">Intended use</dt>
                                    <dd className="mt-1 text-slate-200">{riskCard.intended_use}</dd>
                                  </div>
                                  <div>
                                    <dt className="text-xs uppercase tracking-wide text-slate-500">Limitations</dt>
                                    <dd className="mt-1 text-slate-200">{riskCard.limitations}</dd>
                                  </div>
                                  <div>
                                    <dt className="text-xs uppercase tracking-wide text-slate-500">Training data</dt>
                                    <dd className="mt-1 text-slate-200">{riskCard.training_data}</dd>
                                  </div>
                                  <div>
                                    <dt className="text-xs uppercase tracking-wide text-slate-500">Accuracy</dt>
                                    <dd className="mt-1 text-slate-200">{(riskCard.metrics.accuracy * 100).toFixed(1)}% on {riskCard.metrics.test_samples} test samples</dd>
                                  </div>
                                </dl>
                                <p className="mt-4 text-xs text-slate-500">Last updated {new Date(riskCard.updated_at).toLocaleString()}</p>
                              </div>
                            ) : (
                              <p role="status" className="text-sm text-amber-200">{riskCardError || 'Loading risk card…'}</p>
                            )}
                          </td>
                        </tr>
                      )}
                      </Fragment>
                    )
                  })}
                  {models.length === 0 && (
                    <tr><td colSpan={5} className="px-3 py-10 text-center text-sm text-slate-500">{loadingModels ? 'Loading registry…' : 'No registered versions yet.'}</td></tr>
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </section>

        <section id="search" className="mb-8 rounded-2xl border border-white/10 bg-slate-900/70 p-6">
          <p className="text-xs font-semibold uppercase tracking-[0.18em] text-violet-300">Semantic search</p>
          <h2 className="mt-2 text-xl font-semibold text-white">Search documentation</h2>
          <p className="mt-1 text-sm text-slate-400">Finds risk cards and README sections by meaning, not exact words.</p>
          <form onSubmit={handleSearch} className="mt-5 flex flex-col gap-3 sm:flex-row">
            <input
              type="search"
              value={searchText}
              onChange={(event) => setSearchText(event.target.value)}
              maxLength={500}
              placeholder="Can I use this model to diagnose patients?"
              aria-label="Search documentation"
              className="w-full rounded-lg border border-white/10 bg-slate-950 px-3 py-2 text-sm text-white placeholder:text-slate-600"
            />
            <button type="submit" disabled={searchLoading || !searchText.trim()} className="rounded-lg bg-violet-500 px-5 py-2 text-sm font-semibold text-white transition hover:bg-violet-400 disabled:cursor-not-allowed disabled:opacity-50">
              {searchLoading ? 'Searching…' : 'Search'}
            </button>
          </form>
          <div aria-live="polite">
            {searchError && <p className="mt-4 text-sm text-amber-200">{searchError}</p>}
            {searchResults?.length === 0 && (
              <p className="mt-4 text-sm text-slate-500">No close matches. Try other words, or rebuild the index if it is empty.</p>
            )}
            {searchResults && searchResults.length > 0 && (
              <ul className="mt-5 space-y-3">
                {searchResults.map((result, index) => (
                  <li key={index} className="rounded-xl border border-white/10 bg-slate-950/70 p-4">
                    <div className="flex items-start justify-between gap-3">
                      <h3 className="text-sm font-semibold text-white">{result.source}</h3>
                      <span className="shrink-0 font-mono text-xs text-violet-300">match {result.similarity.toFixed(2)}</span>
                    </div>
                    {/* The first line only repeats the title. */}
                    <p className="mt-2 whitespace-pre-line break-words text-sm text-slate-300">{result.content.split('\n').slice(1).join('\n')}</p>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </section>

        <section id="prediction" className="grid gap-6 xl:grid-cols-[0.85fr_1.15fr]">
          <div className="rounded-2xl border border-white/10 bg-slate-900/70 p-6">
            <p className="text-xs font-semibold uppercase tracking-[0.18em] text-emerald-300">Production inference</p>
            <h2 className="mt-2 text-xl font-semibold text-white">Try a prediction</h2>
            <p className="mt-1 text-sm text-slate-400">Enter 30 numeric features. The sample row is prefilled for a quick demo.</p>
            <form onSubmit={handlePredict} className="mt-5 space-y-4">
              <textarea
                value={featureText}
                onChange={(event) => setFeatureText(event.target.value)}
                rows={6}
                spellCheck={false}
                className="w-full resize-y rounded-xl border border-white/10 bg-slate-950 p-3 font-mono text-xs leading-6 text-slate-200 outline-none transition placeholder:text-slate-600 focus:border-violet-400/70"
                aria-label="Thirty model input features"
              />
              <div className="flex items-center justify-between text-xs text-slate-500">
                <span>30 features · comma or space separated</span>
                <button type="button" className="text-violet-300 hover:text-violet-200" onClick={() => setFeatureText(sampleFeatures.join(', '))}>Load sample</button>
              </div>
              <button type="submit" disabled={busyAction !== '' || !apiOnline} className="w-full rounded-xl border border-emerald-400/30 bg-emerald-500/10 px-4 py-3 text-sm font-semibold text-emerald-200 transition hover:bg-emerald-500/20 disabled:cursor-not-allowed disabled:opacity-50">
                {busyAction === 'predicting' ? 'Predicting…' : 'Run prediction'}
              </button>
            </form>
            {prediction && (
              <div className="mt-5 rounded-xl border border-white/10 bg-slate-950/70 p-4">
                <div className="flex items-end justify-between gap-3">
                  <div>
                    <p className="text-xs uppercase tracking-wide text-slate-500">Predicted class</p>
                    <p className="mt-1 text-3xl font-semibold text-white">Class {prediction.prediction}</p>
                  </div>
                  <span className="rounded-full bg-violet-500/15 px-3 py-1.5 text-xs font-medium text-violet-200">{prediction.model_name} | v{prediction.model_version}</span>
                </div>
                <div className="mt-4 grid grid-cols-2 gap-3">
                  {prediction.classes.map((label, index) => (
                    <div key={label} className="rounded-lg border border-white/5 bg-white/[0.03] p-3">
                      <p className="text-xs text-slate-500">Class {label} probability</p>
                      <p className="mt-1 font-semibold text-white">{(prediction.probabilities[index] * 100).toFixed(1)}%</p>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>

          <div className="space-y-6">
            <div className="rounded-2xl border border-white/10 bg-slate-900/70 p-6">
              <div className="flex flex-wrap items-end justify-between gap-3">
                <div>
                  <p className="text-xs font-semibold uppercase tracking-[0.18em] text-amber-300">Ensemble explanation</p>
                  <h2 className="mt-2 text-xl font-semibold text-white">Tree votes</h2>
                </div>
                {prediction && <span className="text-xs text-slate-400">{prediction.tree_votes.length} trees · result class {prediction.prediction}</span>}
              </div>
              {prediction ? (
                <div className="mt-5">
                  <div className="flex flex-wrap gap-2">
                    {prediction.tree_votes.map((vote, index) => (
                      <div key={index} className={'rounded-lg border px-3 py-2 text-sm ' + (vote === prediction.prediction ? 'border-emerald-400/30 bg-emerald-500/10 text-emerald-200' : 'border-white/10 bg-slate-950 text-slate-300')}>
                        <span className="mr-2 text-xs text-slate-500">Tree {index + 1}</span>
                        <strong>Class {vote}</strong>
                      </div>
                    ))}
                  </div>
                  <div className="mt-5 space-y-2">
                    {voteCounts.map(({ label, count }) => (
                      <div key={label}>
                        <div className="mb-1 flex justify-between text-xs text-slate-400"><span>Class {label}</span><span>{count} vote{count === 1 ? '' : 's'}</span></div>
                        <div className="h-2 overflow-hidden rounded-full bg-slate-800">
                          <div className="h-full rounded-full bg-violet-400" style={{ width: (count / prediction.tree_votes.length * 100) + '%' }} />
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              ) : <p className="mt-5 text-sm text-slate-500">Run a prediction to inspect each tree’s vote.</p>}
            </div>

            <div className="rounded-2xl border border-white/10 bg-slate-900/70 p-6">
              <div className="flex flex-wrap items-end justify-between gap-3">
                <div>
                  <p className="text-xs font-semibold uppercase tracking-[0.18em] text-sky-300">Forest explanation</p>
                  <h2 className="mt-2 text-xl font-semibold text-white">Feature split frequency</h2>
                </div>
                {prediction && <span className="text-xs text-slate-500">Top 8 of {prediction.feature_importances.length}</span>}
              </div>
              {prediction ? (
                <div className="mt-5 space-y-3">
                  {rankedFeatures.map(({ name, score, index }) => (
                    <div key={index}>
                      <div className="mb-1 flex justify-between gap-4 text-xs">
                        <span className="truncate text-slate-300">{name}</span>
                        <span className="shrink-0 font-mono text-slate-400">{(score * 100).toFixed(1)}%</span>
                      </div>
                      <div className="h-2 overflow-hidden rounded-full bg-slate-800">
                        <div className="h-full rounded-full bg-sky-400" style={{ width: (score * 100) + '%' }} />
                      </div>
                    </div>
                  ))}
                </div>
              ) : <p className="mt-5 text-sm text-slate-500">Run a prediction to rank features used by the active forest.</p>}
              <p className="mt-4 text-xs leading-5 text-slate-500">Scores show the normalized frequency of each feature across the forest’s decision splits.</p>
            </div>
          </div>
        </section>

        <footer className="mt-10 border-t border-white/10 py-5 text-xs text-slate-600">
          API: {API_BASE} <span className="mx-2">·</span> Registry: MLflow <span className="mx-2">·</span> Demo dataset: Breast Cancer Wisconsin
        </footer>
      </main>
    </div>
  )
}

export default App
