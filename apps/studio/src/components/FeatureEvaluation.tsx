
import {
      BarChart,
      Bar,
      CartesianGrid,
      XAxis,
      YAxis,
      Tooltip,
      Legend,
      ResponsiveContainer,
    } from "recharts"
    
    import type {
      Evaluation,
    } from "../types/trading"
    
    const units: Record<string, string> = {
      afp: "ng/mL",
      alt: "U/L",
      ast: "U/L",
      tbil: "μmol/L",
      albumin: "g/L",
      inr: "—",
      platelet: "×10⁹/L",
      creatinine: "mg/dL",
      tumor_size_cm: "cm",
      tumor_number: "个",
    }
    
    function fmt(value: number | null) {
      return value == null
        ? "—"
        : value.toLocaleString("en-US", {
            maximumFractionDigits: 4,
          })
    }
    
    export default function FeatureEvaluation({
      evaluation,
    }: {
      evaluation: Evaluation
    }) {
    
      const data = Object.entries(
        evaluation.test.per_feature ?? {}
      ).map(([feature, metrics]) => ({
        feature,
        ...metrics,
        reduction:
          metrics.baseline_rmse != null &&
          metrics.baseline_rmse > 0 &&
          metrics.normalized_rmse != null
            ? 1 - (metrics.normalized_rmse /
              metrics.baseline_rmse) ** 2
            : null,
      }))
    
      if (!data.length) return null
      return (
        <div className="space-y-5">
    
          <section className="panel p-5">
    
            <h2 className="text-sm font-semibold">
              {["MWM-P", "MWM-J"].includes(evaluation.model) ? "Clinical Forecast" : "Feature Reconstruction"}
            </h2>
    
            <p className="text-xs muted mt-1 mb-4">
              各临床特征标准化 RMSE 对比
            </p>
    
            <ResponsiveContainer
              width="100%"
              height={340}
            >
              <BarChart
                data={data}
                layout="vertical"
              >
                <CartesianGrid
                  stroke="var(--border)"
                  horizontal={false}
                />
    
                <XAxis
                  type="number"
                  tick={{ fontSize: 11 }}
                />
    
                <YAxis
                  type="category"
                  dataKey="feature"
                  width={110}
                  tick={{ fontSize: 11 }}
                />
    
                <Tooltip
                  contentStyle={{
                    background: "var(--surface)",
                    borderColor: "var(--border)",
                  }}
                />
    
                <Legend
                  wrapperStyle={{ fontSize: 12 }}
                />
    
                <Bar
                  dataKey="baseline_rmse"
                  name={["MWM-P", "MWM-J"].includes(evaluation.model) ? "Last observed" : evaluation.model === "MWM-D" ? "Decoded persistence" : "Mean Baseline"}
                  fill="#a1a1aa"
                  barSize={9}
                  radius={[0, 2, 2, 0]}
                />
    
                <Bar
                  dataKey="normalized_rmse"
                  name={evaluation.model}
                  fill="#52525b"
                  barSize={9}
                  radius={[0, 2, 2, 0]}
                />
    
              </BarChart>
            </ResponsiveContainer>
    
          </section>
    
          <section className="panel overflow-x-auto">
    
            <div className="p-5 text-sm font-semibold">
              Clinical Feature Metrics
            </div>
    
            <table className="w-full text-xs text-left">
    
              <thead className="muted bg-zinc-500/5">
                <tr>
                  {[
                    "Feature",
                    "Samples",
                    "RMSE (std)",
                    "Baseline",
                    "MSE Reduction",
                    "MAE",
                    "RMSE (raw)",
                    "Unit",
                  ].map(title => (
                    <th
                      key={title}
                      className="px-4 py-3 font-medium whitespace-nowrap"
                    >
                      {title}
                    </th>
                  ))}
                </tr>
              </thead>
    
              <tbody>
                {data.map(row => (
                  <tr
                    key={row.feature}
                    className="border-t"
                    style={{
                      borderColor: "var(--border)",
                    }}
                  >
                    <td className="p-4 font-medium">
                      {row.feature}
                    </td>
                    <td className="p-4">{row.count}</td>
                    <td className="p-4">
                      {fmt(row.normalized_rmse)}
                    </td>
                    <td className="p-4">
                      {fmt(row.baseline_rmse)}
                    </td>
                    <td className={`p-4 ${
                      row.reduction == null
                        ? ""
                        : row.reduction >= 0
                          ? "text-green-600"
                          : "text-red-600"
                    }`}>
                      {row.reduction == null
                        ? "—"
                        : `${(row.reduction * 100).toFixed(1)}%`}
                    </td>
                    <td className="p-4">{fmt(row.mae)}</td>
                    <td className="p-4">{fmt(row.rmse)}</td>
                    <td className="p-4 muted">
                      {units[row.feature] ?? "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
    
            </table>
    
          </section>
    
        </div>
      )
    }
    