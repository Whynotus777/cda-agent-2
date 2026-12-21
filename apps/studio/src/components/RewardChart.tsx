import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import type { RewardPoint } from '../types'

type Props = {
  data: RewardPoint[]
}

export function RewardChart({ data }: Props) {
  return (
    <div className="h-[340px] w-full" data-testid="reward-chart">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 12, right: 16, left: 0, bottom: 8 }}>
          <CartesianGrid stroke="#e4dccb" strokeDasharray="3 3" />
          <XAxis dataKey="episode" tick={{ fill: '#6d675c', fontSize: 12 }} />
          <YAxis tick={{ fill: '#6d675c', fontSize: 12 }} />
          <Tooltip
            contentStyle={{
              background: '#fffcf7',
              border: '1px solid #ddd4c4',
              borderRadius: 8,
            }}
          />
          <Legend />
          <Line
            type="monotone"
            dataKey="train"
            name="Training reward"
            stroke="#c45c26"
            strokeWidth={2.4}
            dot={false}
          />
          <Line
            type="monotone"
            dataKey="untrained_baseline"
            name="Untrained greedy"
            stroke="#8a8478"
            strokeDasharray="6 4"
            strokeWidth={2}
            dot={false}
          />
          <Line
            type="monotone"
            dataKey="trained_eval"
            name="Trained greedy"
            stroke="#1f6f5b"
            strokeWidth={2.2}
            dot={false}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  )
}
