import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'
import App from './App'
import { FALLBACK_RUN } from './api'

afterEach(() => {
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('CDA RL Studio', () => {
  it('renders verified seed-42 fallback telemetry when the API is down', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(() => Promise.reject(new Error('offline'))),
    )
    render(<App />)
    expect(await screen.findByTestId('trained-reward')).toHaveTextContent('50.53')
    expect(screen.getByTestId('untrained-reward')).toHaveTextContent('21.863')
    expect(screen.getByTestId('convergence-badge')).toHaveTextContent('Episode 5')
    expect(screen.getByTestId('data-source')).toHaveTextContent('Offline fallback')
    expect(screen.getByTestId('reward-chart')).toBeInTheDocument()
  })

  it('runs optimization against the live API and updates the trained reward', async () => {
    const liveRun = {
      ...FALLBACK_RUN,
      trained_policy: { ...FALLBACK_RUN.trained_policy, mean_reward: 51.25 },
      reward_lift: 29.387,
    }
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input)
      if (url.endsWith('/api/benchmarks/default')) {
        return new Response(JSON.stringify(FALLBACK_RUN), { status: 200 })
      }
      if (url.endsWith('/api/run') && init?.method === 'POST') {
        return new Response(JSON.stringify(liveRun), { status: 200 })
      }
      return new Response('not found', { status: 404 })
    })
    vi.stubGlobal('fetch', fetchMock)

    render(<App />)
    expect(await screen.findByTestId('data-source')).toHaveTextContent('API live')
    await userEvent.click(screen.getByTestId('run-optimization'))
    await waitFor(() => {
      expect(screen.getByTestId('trained-reward')).toHaveTextContent('51.25')
    })
    expect(fetchMock).toHaveBeenCalledWith(
      '/api/run',
      expect.objectContaining({ method: 'POST' }),
    )
  })

  it('shows the Pareto and pass-trace views', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(() => Promise.reject(new Error('offline'))),
    )
    render(<App />)
    await screen.findByTestId('trained-reward')
    await userEvent.click(screen.getByTestId('tab-pareto'))
    expect(screen.getByTestId('pareto-chart')).toBeInTheDocument()
    await userEvent.click(screen.getByTestId('tab-trace'))
    expect(screen.getByTestId('pass-trace')).toHaveTextContent('UPSIZE_CRITICAL_CELLS')
  })
})
