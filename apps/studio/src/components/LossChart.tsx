
import {
      CartesianGrid,
      Line,
      LineChart,
      XAxis,
      YAxis,
      Tooltip,
      Legend,
      ReferenceLine,
      ResponsiveContainer,
    } from "recharts"
    
    import type {
      HistoryPoint,
    } from "../types/trading"
    
    interface Props {
      history: HistoryPoint[]
      bestEpoch?: number | null
    }
    
    export default function LossChart({
      history,
      bestEpoch,
    }: Props) {
    
      return (
        <section className="panel p-5">
    
          <h2 className="text-sm font-semibold">
            Training & Validation Loss
          </h2>
    
          <p className="text-xs muted mt-1 mb-5">
            Training objective · Lower is better
          </p>
    
          {history.length === 0 ? (
    
            <div className="h-72 flex items-center justify-center text-sm muted">
              暂无训练历史
            </div>
    
          ) : (
    
            <ResponsiveContainer
              width="100%"
              height={320}
            >
              <LineChart data={history}>
    
                <CartesianGrid
                  stroke="var(--border)"
                  vertical={false}
                />
    
                <XAxis
                  dataKey="epoch"
                  tick={{ fontSize: 11 }}
                  stroke="var(--muted)"
                />
    
                <YAxis
                  tick={{ fontSize: 11 }}
                  stroke="var(--muted)"
                  width={65}
                />
    
                <Tooltip
                  contentStyle={{
                    background: "var(--surface)",
                    border: "1px solid var(--border)",
                    color: "var(--foreground)",
                    fontSize: 12,
                  }}
                />
    
                <Legend
                  wrapperStyle={{ fontSize: 12 }}
                />
    
                <Line
                  name="Train Loss"
                  type="linear"
                  dataKey="train_loss"
                  stroke="#71717a"
                  strokeWidth={1.8}
                  dot={false}
                  isAnimationActive={false}
                />
    
                <Line
                  name="Validation Loss"
                  type="linear"
                  dataKey="val_loss"
                  stroke="#dc2626"
                  strokeWidth={1.8}
                  dot={false}
                  isAnimationActive={false}
                />
    
                <Line
                  name="Validation Baseline"
                  type="linear"
                  dataKey="val_baseline_mse"
                  stroke="#a1a1aa"
                  strokeDasharray="5 5"
                  dot={false}
                  isAnimationActive={false}
                />
    
                {bestEpoch != null && (
                  <ReferenceLine
                    x={bestEpoch}
                    stroke="#16a34a"
                    strokeDasharray="4 4"
                    label={{
                      value: `Best ${bestEpoch}`,
                      fontSize: 11,
                      fill: "#16a34a",
                    }}
                  />
                )}
    
              </LineChart>
            </ResponsiveContainer>
    
          )}
    
        </section>
      )
    }
    