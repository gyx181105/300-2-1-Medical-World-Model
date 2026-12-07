
import {
      CartesianGrid,
      Line,
      LineChart,
      XAxis,
      YAxis,
      Tooltip,
      Legend,
      ResponsiveContainer,
    } from "recharts"
    
    import type {
      RolloutMetric,
    } from "../types/dynamics"
    
    export default function DynamicsEvaluation({
      rollout,
      model = "MWM-D",
    }: {
      rollout: RolloutMetric[]
      model?: string
    }) {
    
      const data = rollout.map(item => ({
        ...item,
        label: `T+${item.horizon}`,
      }))
    
      if (!data.length) {
        return (
          <div className="panel p-5 muted text-sm">
            暂无动力学评估数据
          </div>
        )
      }
    
      return (
        <div className="space-y-5">
    
          <section className="panel p-5">
    
            <h2 className="text-sm font-semibold">
              Multi-step Rollout Error
            </h2>
    
            <p className="text-xs muted mt-1 mb-5">
              连续病程推演 · {["MWM-P", "MWM-J"].includes(model) ? "Clinical normalized MSE" : "Latent MSE"}
            </p>
    
            <ResponsiveContainer
              width="100%"
              height={300}
            >
              <LineChart data={data}>
    
                <CartesianGrid
                  stroke="var(--border)"
                  vertical={false}
                />
    
                <XAxis
                  dataKey="label"
                  tick={{ fontSize: 11 }}
                />
    
                <YAxis
                  tick={{ fontSize: 11 }}
                  width={70}
                />
    
                <Tooltip />
    
                <Legend
                  wrapperStyle={{ fontSize: 12 }}
                />
    
                <Line
                  name={model}
                  dataKey="mse"
                  stroke="#dc2626"
                  strokeWidth={2}
                  type="linear"
                />
    
                <Line
                  name="Persistence"
                  dataKey="baseline_mse"
                  stroke="#a1a1aa"
                  strokeDasharray="4 4"
                  strokeWidth={1.5}
                  type="linear"
                />
    
              </LineChart>
            </ResponsiveContainer>
    
          </section>
    
          <section className="panel overflow-x-auto">
    
            <div className="p-5 text-sm font-semibold">
              Rollout Metrics
            </div>
    
            <table className="w-full text-xs text-left">
    
              <thead className="muted">
    
                <tr>
                  {[
                    "Horizon",
                    "Samples",
                    ["MWM-P", "MWM-J"].includes(model) ? "Clinical MSE" : "Latent MSE",
                    "Persistence",
                    "Reduction",
                    "Cosine",
                  ].map(label => (
                    <th
                      key={label}
                      className="p-4 font-medium"
                    >
                      {label}
                    </th>
                  ))}
                </tr>
    
              </thead>
    
              <tbody>
    
                {data.map(item => (
                  <tr
                    key={item.horizon}
                    className="border-t"
                    style={{
                      borderColor: "var(--border)",
                    }}
                  >
                    <td className="p-4">
                      {item.label}
                    </td>
    
                    <td className="p-4">
                      {item.count}
                    </td>
    
                    <td className="p-4">
                      {item.mse.toFixed(6)}
                    </td>
    
                    <td className="p-4">
                      {item.baseline_mse.toFixed(6)}
                    </td>
    
                    <td className={
                      `p-4 ${
                        item.improvement == null
                          ? ""
                          : item.improvement >= 0
                            ? "text-green-600"
                            : "text-red-600"
                      }`
                    }>
                      {item.improvement == null
                        ? "—"
                        : `${(
                            item.improvement * 100
                          ).toFixed(2)}%`}
                    </td>
    
                    <td className="p-4">
                      {item.cosine_similarity?.toFixed(4) ?? "—"}
                    </td>
    
                  </tr>
                ))}
    
              </tbody>
    
            </table>
    
          </section>
    
        </div>
      )
    }
    