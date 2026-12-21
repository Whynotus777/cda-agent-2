import { useMemo, useState } from 'react'
import type { PassStep } from '../types'
import { formatDelta, formatNumber } from '../api'

type Props = {
  trained: PassStep[]
  untrained?: PassStep[]
}

export function PassTrace({ trained, untrained = [] }: Props) {
  const [mode, setMode] = useState<'trained' | 'untrained'>('trained')
  const [selected, setSelected] = useState(0)
  const steps = mode === 'trained' ? trained : untrained
  const current = steps[Math.min(selected, Math.max(steps.length - 1, 0))]

  const netlist = useMemo(() => {
    return steps
      .map((step) => {
        const marker = step.step === current?.step ? '>' : ' '
        return `${marker} ${String(step.step).padStart(2, '0')}  ${step.action_name.padEnd(28, ' ')}  dA ${formatDelta(step.delta_area, 0).padStart(8, ' ')}  dP ${formatDelta(step.delta_power, 1).padStart(7, ' ')}  dD ${formatDelta(step.delta_delay, 3).padStart(8, ' ')}`
      })
      .join('\n')
  }, [steps, current])

  return (
    <div className="grid gap-4 lg:grid-cols-[minmax(0,1.3fr)_minmax(260px,0.7fr)]">
      <div className="overflow-hidden rounded-xl border border-[#2c281f] bg-[#171511] text-[#ece6d8]">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#2c281f] px-4 py-3">
          <div>
            <div className="studio-sans text-xs uppercase tracking-[0.16em] text-[#b3aa98]">
              offline_netlist.v · 7nm surrogate
            </div>
            <div className="studio-mono text-sm">synthesis / place / opt pass trace</div>
          </div>
          <div className="flex gap-2 studio-sans text-xs">
            <button
              type="button"
              className={`rounded-full px-3 py-1 ${mode === 'trained' ? 'bg-[#c45c26] text-white' : 'bg-[#2c281f] text-[#ece6d8]'}`}
              onClick={() => {
                setMode('trained')
                setSelected(0)
              }}
            >
              RL-optimized
            </button>
            <button
              type="button"
              className={`rounded-full px-3 py-1 ${mode === 'untrained' ? 'bg-[#c45c26] text-white' : 'bg-[#2c281f] text-[#ece6d8]'}`}
              onClick={() => {
                setMode('untrained')
                setSelected(0)
              }}
            >
              Untrained
            </button>
          </div>
        </div>
        <pre
          className="studio-mono max-h-[420px] overflow-auto px-4 py-3 text-[12px] leading-6"
          data-testid="pass-trace"
        >
          {netlist || '# no pass trace'}
        </pre>
      </div>
      <div className="rounded-xl border border-[#ddd4c4] bg-[#fffcf7] p-4">
        <div className="studio-sans text-xs uppercase tracking-[0.16em] text-[#6d675c]">Selected pass</div>
        {current ? (
          <div className="mt-3 space-y-3">
            <div>
              <div className="text-2xl">{current.action_name}</div>
              <p className="studio-sans mt-1 text-sm text-[#6d675c]">{current.description}</p>
            </div>
            <label className="studio-sans block text-sm text-[#6d675c]">
              Step {current.step} of {steps.length}
              <input
                className="mt-2 w-full"
                type="range"
                min={0}
                max={Math.max(steps.length - 1, 0)}
                value={Math.min(selected, Math.max(steps.length - 1, 0))}
                onChange={(event) => setSelected(Number(event.target.value))}
              />
            </label>
            <dl className="studio-sans grid grid-cols-2 gap-3 text-sm">
              <div>
                <dt className="text-[#6d675c]">Δ area</dt>
                <dd className="text-lg">{formatDelta(current.delta_area, 0)} µm²</dd>
              </div>
              <div>
                <dt className="text-[#6d675c]">Δ power</dt>
                <dd className="text-lg">{formatDelta(current.delta_power, 1)} mW</dd>
              </div>
              <div>
                <dt className="text-[#6d675c]">Δ delay</dt>
                <dd className="text-lg">{formatDelta(current.delta_delay, 3)} ns</dd>
              </div>
              <div>
                <dt className="text-[#6d675c]">Reward</dt>
                <dd className="text-lg">{formatNumber(current.reward, 3)}</dd>
              </div>
              <div>
                <dt className="text-[#6d675c]">Area</dt>
                <dd>{formatNumber(current.area, 0)} µm²</dd>
              </div>
              <div>
                <dt className="text-[#6d675c]">Power</dt>
                <dd>{formatNumber(current.power, 1)} mW</dd>
              </div>
              <div>
                <dt className="text-[#6d675c]">Delay</dt>
                <dd>{formatNumber(current.delay, 3)} ns</dd>
              </div>
              <div>
                <dt className="text-[#6d675c]">Stage</dt>
                <dd>{current.stage ?? '—'}</dd>
              </div>
            </dl>
          </div>
        ) : (
          <p className="studio-sans mt-3 text-sm text-[#6d675c]">Run an optimization to populate the trace.</p>
        )}
      </div>
    </div>
  )
}
