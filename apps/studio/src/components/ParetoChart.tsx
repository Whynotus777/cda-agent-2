import {
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from 'recharts'
import type { ParetoPoint } from '../types'
import { formatNumber } from '../api'

type Props = {
  points: ParetoPoint[]
}

const SOURCE_COLOR: Record<string, string> = {
  baseline: '#1c1915',
  untrained: '#8a8478',
  trained: '#1f6f5b',
  training: '#c45c26',
}

function scatterData(points: ParetoPoint[], source: string) {
  return points
    .filter((point) => point.source === source && point.area != null && point.power != null)
    .map((point) => ({
      ...point,
      area: point.area as number,
      power: point.power as number,
      delay: point.delay ?? 0,
    }))
}

export function ParetoChart({ points }: Props) {
  const front = points.filter((point) => point.pareto)
  return (
    <div className="grid gap-4 lg:grid-cols-[minmax(0,1.4fr)_minmax(280px,0.8fr)]">
      <div className="h-[380px] w-full" data-testid="pareto-chart">
        <ResponsiveContainer width="100%" height="100%">
          <ScatterChart margin={{ top: 12, right: 16, left: 8, bottom: 8 }}>
            <CartesianGrid stroke="#e4dccb" strokeDasharray="3 3" />
            <XAxis
              type="number"
              dataKey="area"
              name="Area"
              unit=" µm²"
              domain={['dataMin - 2000', 'dataMax + 2000']}
              tick={{ fill: '#6d675c', fontSize: 12 }}
            />
            <YAxis
              type="number"
              dataKey="power"
              name="Power"
              unit=" mW"
              domain={['dataMin - 8', 'dataMax + 8']}
              tick={{ fill: '#6d675c', fontSize: 12 }}
            />
            <ZAxis type="number" dataKey="delay" range={[60, 220]} name="Delay" unit=" ns" />
            <Tooltip
              cursor={{ strokeDasharray: '3 3' }}
              formatter={(value, name) => [formatNumber(Number(value), 3), String(name)]}
              contentStyle={{
                background: '#fffcf7',
                border: '1px solid #ddd4c4',
                borderRadius: 8,
              }}
            />
            <Legend />
            <Scatter name="Baseline synthesis" data={scatterData(points, 'baseline')} fill={SOURCE_COLOR.baseline} />
            <Scatter name="Untrained passes" data={scatterData(points, 'untrained')} fill={SOURCE_COLOR.untrained} />
            <Scatter name="RL-optimized passes" data={scatterData(points, 'trained')} fill={SOURCE_COLOR.trained} />
            <Scatter name="Training episode finals" data={scatterData(points, 'training')} fill={SOURCE_COLOR.training} />
          </ScatterChart>
        </ResponsiveContainer>
      </div>
      <div className="overflow-hidden rounded-xl border border-[#ddd4c4] bg-[#171511] text-[#ece6d8]">
        <div className="border-b border-[#2c281f] px-4 py-3 studio-sans text-xs uppercase tracking-[0.16em] text-[#b3aa98]">
          Pareto front · min area / power / delay
        </div>
        <div className="max-h-[332px] overflow-auto">
          <table className="w-full studio-mono text-xs">
            <thead className="sticky top-0 bg-[#171511] text-[#b3aa98]">
              <tr>
                <th className="px-3 py-2 text-left font-medium">Point</th>
                <th className="px-3 py-2 text-right font-medium">Area</th>
                <th className="px-3 py-2 text-right font-medium">Power</th>
                <th className="px-3 py-2 text-right font-medium">Delay</th>
              </tr>
            </thead>
            <tbody>
              {front.map((point) => (
                <tr key={point.id} className="border-t border-[#2c281f]">
                  <td className="px-3 py-2">{point.id}</td>
                  <td className="px-3 py-2 text-right">{formatNumber(point.area, 0)}</td>
                  <td className="px-3 py-2 text-right">{formatNumber(point.power, 1)}</td>
                  <td className="px-3 py-2 text-right">{formatNumber(point.delay, 3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  )
}
