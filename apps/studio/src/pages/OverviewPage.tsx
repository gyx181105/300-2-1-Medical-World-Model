
import { useQuery } from "@tanstack/react-query"
import { Link } from "react-router-dom"
import { ArrowUpRight } from "lucide-react"

import { fetchRuns } from "../lib/api"
import MetricCard from "../components/MetricCard"

const models = [
  {
    name: "MWM-O",
    description: "Observation Model · 观测模型",
  },
  {
    name: "MWM-D",
    description: "Dynamics Model · 动力学模型",
  },
  {
    name: "MWM-P",
    description: "Prediction Model · 预测模型",
  },
  {name:"MWM-J",description:"Joint World Model · 联合训练"},
  {name:"MWM-U",description:"Uncertainty Model · 概率预测"},
  {name:"MWM-C",description:"Conformal Calibration · 患者级校准"},
]

export default function OverviewPage() {

  const query = useQuery({
    queryKey: ["training-runs"],
    queryFn: fetchRuns,
    refetchInterval: 3000,
  })

  const runs = query.data ?? []

  const completed = runs.filter(
    run => run.status === "completed"
  )

  return (
    <div className="space-y-6">

      <header>
        <div className="text-xs muted tracking-wider">
          DR.SEEK RESEARCH
        </div>
        <h1 className="text-3xl font-semibold mt-2 tracking-tight">
          Medical World Model
        </h1>
        <p className="text-sm muted mt-2">
          医疗世界模型研发工作台
        </p>
      </header>

      {query.isPending && (
        <p className="text-xs muted">正在读取实验...</p>
      )}

      {query.error && (
        <p className="text-sm text-red-500">
          {String(query.error)}
        </p>
      )}

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">

        <MetricCard
          label="Model Architecture"
          value={models.length}
          description="O / D / P / J / U / C"
        />

        <MetricCard
          label="Training Runs"
          value={query.data ? runs.length : "—"}
        />

        <MetricCard
          label="Completed Runs"
          value={query.data ? completed.length : "—"}
        />

        <MetricCard
          label="Completed Modules"
          value={
            query.data
              ? models.filter(model =>
                  completed.some(
                    run => run.model === model.name
                  )
                ).length
              : "—"
          }
        />

      </div>

      <h2 className="text-sm font-semibold">
        Model Architecture
      </h2>

      <div className="grid md:grid-cols-3 gap-4">

        {models.map(model => {

          const run =
            completed.find(r =>
              r.model === model.name &&
              r.id === model.name.toLowerCase()+"-v01"
            ) ??
            completed.find(r =>
              r.model === model.name
            )

          return (
            <section
              key={model.name}
              className="panel p-5"
            >
              <div className="flex justify-between items-center">
                <h3 className="font-semibold">
                  {model.name}
                </h3>
                <span className={`text-xs ${
                  run ? "text-green-600" : "muted"
                }`}>
                  {run ? "● Completed" : "○ 未发现完成实验"}
                </span>
              </div>

              <p className="text-xs muted mt-1">{run ? `${run.id} · ${run.version ?? "—"}` : "—"}</p>
              <p className="text-xs muted mt-2">
                {model.description}
              </p>

              <div className="metric-value text-3xl mt-8">
                {model.name === "MWM-C" ? (run?.patient_picp90 == null ? "—" : (run.patient_picp90*100).toFixed(2)+"%") : model.name === "MWM-U" ? (run?.test_nll?.toFixed(4) ?? "—") : (run?.test_mse?.toFixed(4) ?? "—")}
              </div>

              <p className="text-xs muted mt-1">
                {model.name === "MWM-C" ? "90% Patient PICP · macro" : model.name === "MWM-U" ? "Test NLL" : "Test MSE"}
              </p>
            </section>
          )
        })}

      </div>

      <section className="panel p-5">

        <div className="flex justify-between items-center mb-4">
          <h2 className="text-sm font-semibold">
            Training Experiments
          </h2>

          <Link
            to="/training"
            className="flex items-center gap-1 text-xs muted"
          >
            Training Center
            <ArrowUpRight size={13} />
          </Link>
        </div>

        {runs.map(run => (
          <div
            key={run.id}
            className="flex items-center justify-between gap-3 py-4 border-t text-xs"
            style={{ borderColor: "var(--border)" }}
          >
            <div>
              <div className="font-medium">
                {run.id}
              </div>
              <div className="muted mt-1">
                {run.model}
              </div>
            </div>

            <span className="muted">
              {run.model === "MWM-C" ? "Calibration" : `Epoch ${run.epoch}`}
            </span>

            <span className={
              run.status === "completed"
                ? "text-green-600"
                : "muted"
            }>
              {run.status}
            </span>
          </div>
        ))}

        {!runs.length && (
          <p className="text-xs muted">
            暂无训练实验
          </p>
        )}

      </section>

    </div>
  )
}
