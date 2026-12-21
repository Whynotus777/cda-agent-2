export type PpaPoint = {
  area: number | null
  power: number | null
  delay: number | null
  wns?: number | null
  utilization?: number | null
  stage?: string | null
}

export type RewardPoint = {
  episode: number
  train: number
  untrained_baseline: number
  trained_eval: number
}

export type ParetoPoint = {
  id: string
  source: string
  area: number | null
  power: number | null
  delay: number | null
  wns?: number | null
  step?: number
  episode?: number
  action_name?: string
  pareto?: boolean
}

export type PassStep = {
  step: number
  action: number
  action_name: string
  description: string
  reward: number
  area: number | null
  power: number | null
  delay: number | null
  wns: number | null
  utilization: number | null
  stage: string | null
  delta_area: number | null
  delta_power: number | null
  delta_delay: number | null
}

export type StudioRun = {
  seed: number
  episodes: number
  eval_episodes: number
  max_steps: number
  device?: string
  weights: { area: number; power: number; delay: number }
  untrained_policy: { mean_reward: number; std_reward: number; episode_rewards?: number[] }
  trained_policy: {
    mean_reward: number
    std_reward: number
    min_reward?: number
    max_reward?: number
    episode_rewards?: number[]
  }
  reward_lift: number
  convergence: {
    converged: boolean
    episode: number | null
    window?: number
    baseline_moving_average: number
    final_moving_average: number
    improvement: number
  }
  latency: {
    mean_inference_ms: number
    mean_train_step_ms: number
    traced_inference_ms?: number
  }
  train_episode_rewards: number[]
  reward_curve: RewardPoint[]
  ppa: {
    baseline: PpaPoint
    untrained: PpaPoint
    trained: PpaPoint
    clock_period_ns: number
  }
  pareto: { points: ParetoPoint[]; front: ParetoPoint[] }
  pass_trace: PassStep[]
  untrained_pass_trace?: PassStep[]
  notes?: string
  cached?: boolean
  verified_seed42?: boolean
}

export type RunControls = {
  seed: number
  episodes: number
  area: number
  power: number
  delay: number
}

export type DataSource = 'live' | 'fallback'
