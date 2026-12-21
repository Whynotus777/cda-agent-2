import { useEffect, useMemo, useState } from 'react'
import { formatNumber, loadDefaultBenchmark, runOptimization } from './api'
import { ParetoChart } from './components/ParetoChart'
import { PassTrace } from './components/PassTrace'
import { RewardChart } from './components/RewardChart'
import type { DataSource, RunControls, StudioRun } from './types'

const DEFAULT_CONTROLS: RunControls = {
  seed: 42,
  episodes: 30,
  area: 0.6,
  power: 0.8,
  delay: 1.0,
}

type View = 'run' | 'pareto' | 'trace'

function Kpi({
  label,
  value,
  hint,
  testId,
}: {
  label: string
  value: string
  hint?: string
  testId?: string
}) {
  return (
    <div className="rounded-xl border border-[#ddd4c4] bg-[#fffcf7] px-4 py-3">
      <div className="studio-sans text-[11px] uppercase tracking-[0.16em] text-[#6d675c]">{label}</div>
      <div className="mt-1 text-2xl" data-testid={testId}>
        {value}
      </div>
      {hint ? <div className="studio-sans mt-1 text-xs text-[#6d675c]">{hint}</div> : null}
    </div>
  )
}

export default function App() {
  const [view, setView] = useState<View>('run')
  const [controls, setControls] = useState<RunControls>(DEFAULT_CONTROLS)
  const [run, setRun] = useState<StudioRun | null>(null)
  const [source, setSource] = useState<DataSource>('fallback')
  const [status, setStatus] = useState('Loading verified seed-42 benchmark…')
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    let cancelled = false
    loadDefaultBenchmark().then(({ run: next, source: nextSource }) => {
      if (cancelled) return
      setRun(next)
      setSource(nextSource)
      setStatus(
        nextSource === 'live'
          ? 'Live Studio API · verified seed-42 telemetry'
          : 'Offline demo · verified seed-42 benchmark telemetry',
      )
    })
    return () => {
      cancelled = true
    }
  }, [])

  const convergenceLabel = useMemo(() => {
    if (!run) return '—'
    if (!run.convergence.converged || run.convergence.episode == null) return 'Not converged'
    return `Episode ${run.convergence.episode}`
  }, [run])

  async function onRun() {
    setBusy(true)
    setError(null)
    setStatus('Running deterministic RL sweep on the surrogate PPA environment…')
    try {
      const result = await runOptimization(controls)
      setRun(result.run)
      setSource(result.source)
      setStatus(
        result.source === 'live'
          ? `Live run complete · seed ${result.run.seed} · ${result.run.episodes} episodes`
          : 'Offline demo fallback · showing verified seed-42 benchmark data',
      )
      setView('run')
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Optimization failed')
      setStatus('Run failed')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="mx-auto min-h-screen max-w-7xl px-5 py-6">
      <header className="mb-6 flex flex-wrap items-end justify-between gap-4 border-b border-[#ddd4c4] pb-5">
        <div>
          <div className="studio-sans text-xs uppercase tracking-[0.22em] text-[#c45c26]">
            CDA Agent · offline surrogate PPA
          </div>
          <h1 className="mt-1 text-4xl tracking-tight">Autonomous RL Studio</h1>
          <p className="studio-sans mt-2 max-w-2xl text-sm text-[#6d675c]">
            Train and inspect a DQN policy that chooses among 17 physical-design actions.
            Reward, Pareto, and pass traces come from the real seeded benchmark runner.
          </p>
        </div>
        <div className="studio-sans rounded-full border border-[#ddd4c4] bg-[#fffcf7] px-4 py-2 text-xs text-[#6d675c]">
          <span data-testid="data-source">{source === 'live' ? 'API live' : 'Offline fallback'}</span>
          <span className="mx-2">·</span>
          <span data-testid="run-status">{status}</span>
        </div>
      </header>

      <section className="mb-6 grid gap-4 rounded-2xl border border-[#ddd4c4] bg-[#fffcf7] p-4 lg:grid-cols-[1.2fr_0.8fr]">
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
          <label className="studio-sans text-xs text-[#6d675c]">
            Seed
            <input
              data-testid="seed-input"
              className="mt-1 w-full rounded-lg border border-[#ddd4c4] bg-white px-3 py-2 text-sm text-[#1c1915]"
              type="number"
              value={controls.seed}
              onChange={(event) => setControls({ ...controls, seed: Number(event.target.value) })}
            />
          </label>
          <label className="studio-sans text-xs text-[#6d675c]">
            Episodes
            <input
              data-testid="episodes-input"
              className="mt-1 w-full rounded-lg border border-[#ddd4c4] bg-white px-3 py-2 text-sm text-[#1c1915]"
              type="number"
              min={1}
              max={80}
              value={controls.episodes}
              onChange={(event) => setControls({ ...controls, episodes: Number(event.target.value) })}
            />
          </label>
          <label className="studio-sans text-xs text-[#6d675c]">
            Area weight
            <input
              data-testid="area-weight"
              className="mt-1 w-full rounded-lg border border-[#ddd4c4] bg-white px-3 py-2 text-sm text-[#1c1915]"
              type="number"
              step={0.1}
              min={0}
              value={controls.area}
              onChange={(event) => setControls({ ...controls, area: Number(event.target.value) })}
            />
          </label>
          <label className="studio-sans text-xs text-[#6d675c]">
            Power weight
            <input
              data-testid="power-weight"
              className="mt-1 w-full rounded-lg border border-[#ddd4c4] bg-white px-3 py-2 text-sm text-[#1c1915]"
              type="number"
              step={0.1}
              min={0}
              value={controls.power}
              onChange={(event) => setControls({ ...controls, power: Number(event.target.value) })}
            />
          </label>
          <label className="studio-sans text-xs text-[#6d675c]">
            Delay weight
            <input
              data-testid="delay-weight"
              className="mt-1 w-full rounded-lg border border-[#ddd4c4] bg-white px-3 py-2 text-sm text-[#1c1915]"
              type="number"
              step={0.1}
              min={0}
              value={controls.delay}
              onChange={(event) => setControls({ ...controls, delay: Number(event.target.value) })}
            />
          </label>
        </div>
        <div className="flex items-end justify-end">
          <button
            type="button"
            data-testid="run-optimization"
            className="studio-sans rounded-full bg-[#c45c26] px-5 py-2.5 text-sm font-medium text-[#fffaf4] disabled:opacity-60"
            onClick={onRun}
            disabled={busy}
          >
            {busy ? 'Running…' : 'Run Optimization'}
          </button>
        </div>
      </section>

      {error ? (
        <div className="studio-sans mb-4 rounded-xl border border-[#c45c26] bg-[#fff4ec] px-4 py-3 text-sm text-[#8a3b16]">
          {error}
        </div>
      ) : null}

      <section className="mb-6 grid gap-3 sm:grid-cols-2 xl:grid-cols-5">
        <Kpi
          label="Untrained reward"
          value={formatNumber(run?.untrained_policy.mean_reward, 3)}
          hint="Greedy eval mean"
          testId="untrained-reward"
        />
        <Kpi
          label="Trained reward"
          value={formatNumber(run?.trained_policy.mean_reward, 3)}
          hint={`Lift ${formatNumber(run?.reward_lift, 3)}`}
          testId="trained-reward"
        />
        <Kpi
          label="Convergence"
          value={convergenceLabel}
          hint={run ? `Final MA ${formatNumber(run.convergence.final_moving_average, 3)}` : undefined}
          testId="convergence-badge"
        />
        <Kpi
          label="Inference latency"
          value={run ? `${formatNumber(run.latency.mean_inference_ms, 3)} ms` : '—'}
          hint="Greedy action select"
          testId="inference-latency"
        />
        <Kpi
          label="Trained PPA"
          value={
            run
              ? `${(run.ppa.trained.delay ?? 0).toFixed(3)} ns`
              : '—'
          }
          hint={
            run
              ? `${formatNumber(run.ppa.trained.area, 0)} µm² · ${formatNumber(run.ppa.trained.power, 1)} mW`
              : undefined
          }
          testId="trained-ppa"
        />
      </section>

      <nav className="studio-sans mb-4 flex flex-wrap gap-2">
        {(
          [
            ['run', 'Optimization Run & Reward Curve'],
            ['pareto', 'PPA Pareto Frontier'],
            ['trace', 'Pass & Gate Trace'],
          ] as Array<[View, string]>
        ).map(([id, label]) => (
          <button
            key={id}
            type="button"
            data-testid={`tab-${id}`}
            onClick={() => setView(id)}
            className={`rounded-full px-4 py-2 text-sm ${
              view === id ? 'bg-[#1c1915] text-[#f6f3ec]' : 'border border-[#ddd4c4] bg-[#fffcf7] text-[#1c1915]'
            }`}
          >
            {label}
          </button>
        ))}
      </nav>

      <section className="rounded-2xl border border-[#ddd4c4] bg-[#fffcf7] p-4">
        {view === 'run' ? (
          <div>
            <div className="mb-3 flex flex-wrap items-end justify-between gap-2">
              <div>
                <h2 className="text-2xl">Episode reward curve</h2>
                <p className="studio-sans text-sm text-[#6d675c]">
                  Training reward versus untrained and trained greedy baselines.
                </p>
              </div>
              <div className="studio-sans text-xs text-[#6d675c]">
                seed {run?.seed ?? '—'} · {run?.episodes ?? '—'} train episodes · {run?.max_steps ?? '—'} max steps
              </div>
            </div>
            {run ? <RewardChart data={run.reward_curve} /> : <div className="h-[340px]" />}
          </div>
        ) : null}

        {view === 'pareto' ? (
          <div>
            <div className="mb-3">
              <h2 className="text-2xl">PPA Pareto frontier</h2>
              <p className="studio-sans text-sm text-[#6d675c]">
                Area vs power, with delay encoded as marker size. Baseline synthesis is compared with untrained and RL-optimized passes.
              </p>
            </div>
            {run ? <ParetoChart points={run.pareto.points} /> : null}
            {run ? (
              <div className="studio-sans mt-4 grid gap-3 sm:grid-cols-3 text-sm">
                <div className="rounded-lg bg-[#efeae0] px-3 py-2">
                  Baseline · {formatNumber(run.ppa.baseline.area, 0)} µm² · {formatNumber(run.ppa.baseline.power, 1)} mW ·{' '}
                  {formatNumber(run.ppa.baseline.delay, 3)} ns
                </div>
                <div className="rounded-lg bg-[#efeae0] px-3 py-2">
                  Untrained · {formatNumber(run.ppa.untrained.area, 0)} µm² · {formatNumber(run.ppa.untrained.power, 1)} mW ·{' '}
                  {formatNumber(run.ppa.untrained.delay, 3)} ns
                </div>
                <div className="rounded-lg bg-[#efeae0] px-3 py-2">
                  RL-optimized · {formatNumber(run.ppa.trained.area, 0)} µm² · {formatNumber(run.ppa.trained.power, 1)} mW ·{' '}
                  {formatNumber(run.ppa.trained.delay, 3)} ns
                </div>
              </div>
            ) : null}
          </div>
        ) : null}

        {view === 'trace' ? (
          <div>
            <div className="mb-3">
              <h2 className="text-2xl">Pass and gate trace</h2>
              <p className="studio-sans text-sm text-[#6d675c]">
                Step-by-step synthesis actions with delta area, power, and delay.
              </p>
            </div>
            {run ? <PassTrace trained={run.pass_trace} untrained={run.untrained_pass_trace} /> : null}
          </div>
        ) : null}
      </section>

      <footer className="studio-sans mt-6 text-xs text-[#6d675c]">
        Surrogate metrics are for reproducible RL development. They are not silicon PPA results.
      </footer>
    </div>
  )
}
