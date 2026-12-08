import LiveTraining from "../components/LiveTraining"
import AlgorithmComparison from "../components/AlgorithmComparison"
import StateEvolution from "../components/StateEvolution"
import AlgorithmJobs from "../components/AlgorithmJobs"
import { useState } from "react"
import { useSearchParams } from "react-router-dom"
import { useQuery } from "@tanstack/react-query"
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
  ResponsiveContainer,
  CartesianGrid,
} from "recharts"

type Metric = { horizon: number; mse: number; baseline_mse: number }
type Run = {
  id: string
  protocol_id: string
  control_id: string
  config_id: string
  controls: Record<string, unknown>
  algorithm: {
    type: string
    gate?: string
    tau_days?: number
    step_days?: number
  }
  config: {
    clinical_weight?: number
    time_weight?: number
    parameters?: number
    seed?: number
    observation_checkpoint?: string
    data?: string
    epochs?: number
    batch_size?: number
    lr?: number
    patience?: number
    rollout_steps?: number
    device?: string
  }
  history: {
    epoch: number
    train_loss: number
    val_loss: number
    train_supervised_loss?: number
    train_time_loss?: number
    train_clinical_loss?: number
  }[]
  report: {
    best_epoch?: number
    test: {
      mse?: number
      rollout?: Metric[]
      per_feature?: Record<
        string,
        {
          normalized_rmse?: number
          mae?: number
          rmse?: number
          baseline_mae?: number
          mae_improvement?: number
          bias?: number
          r2?: number
          count?: number
        }
      >
    }
    time_consistency?: {
      origins: number
      zero_time_mse: number
      scenarios: { days: number; mse: number }[]
    }
  }
}

const fmt = (v?: number) =>
  typeof v === "number" && Number.isFinite(v) ? v.toFixed(6) : "—"
const colors = ["#dc2626", "#2563eb", "#0d9488", "#9333ea", "#d97706"]
const tabs = ["live", "train", "batch", "compare", "inspect"] as const

function parseLabTab(value: string | null): (typeof tabs)[number] {
  return (tabs as readonly string[]).includes(value ?? "")
    ? (value as (typeof tabs)[number])
    : "train"
}

function shortRun(id: string) {
  return id.length > 18 ? id.slice(0, 8) + "…" + id.slice(-6) : id
}

function gateLabel(r: Run) {
  if (r.algorithm.type === "neural_ode")
    return `RK4 / ${r.algorithm.step_days ?? 30}d`
  return `${r.algorithm.gate ?? "—"} / ${r.algorithm.tau_days ?? "—"}`
}

export default function AlgorithmLab() {
  const [params, setParams] = useSearchParams()
  const tab = parseLabTab(params.get("tab"))
  const comparisonId = params.get("comparison") ?? ""

  function openTab(next: (typeof tabs)[number], comparison = "") {
    const nextParams = new URLSearchParams()
    nextParams.set("tab", next)
    if (comparison) nextParams.set("comparison", comparison)
    setParams(nextParams)
  }

  const query = useQuery({
    queryKey: ["dynamics-experiments"],
    queryFn: async () => {
      const res = await fetch("/api/v1/training/runs/algorithms/dynamics", {
        cache: "no-store",
      })
    if (!res.ok) throw new Error("API " + res.status)
      return ((await res.json()) as { runs: Run[] }).runs
    },
    refetchInterval: 10000,
  })
  const [protocol, setProtocol] = useState("")
  const [algorithm, setAlgorithm] = useState("all")
  const [strict, setStrict] = useState(false)
  const [control, setControl] = useState("")
  const [id, setId] = useState("")
  const [showControls, setShowControls] = useState(false)

  const all = query.data ?? []
  const groups = [...new Set(all.map((r) => r.protocol_id))]
  const inspectedProtocol = tab === "inspect" ? all.find(r => r.id === id)?.protocol_id : undefined
  const active = inspectedProtocol ?? (groups.includes(protocol) ? protocol : groups[0])
  const family = all.filter((r) => r.protocol_id === active)
  const controls = [...new Set(family.map((r) => r.control_id))]
  const activeControl = controls.includes(control) ? control : controls[0]
  const runs = family.filter(
    (r) =>
      (!strict || r.control_id === activeControl) &&
      (algorithm === "all" || r.algorithm.type === algorithm),
  )
  const varying = Object.keys(family[0]?.controls ?? {}).filter(
    (k) => new Set(runs.map((r) => JSON.stringify(r.controls[k]))).size > 1,
  )
  const selected = runs.find((r) => r.id === id) ?? runs[0]
  const horizons = [
    ...new Set(
      runs.flatMap((r) => (r.report.test.rollout ?? []).map((m) => m.horizon)),
    ),
  ].sort((a, b) => a - b)
  const data = horizons.map((h) =>
    Object.assign(
      { horizon: h },
      ...runs.map((r) => ({
        [r.id]: r.report.test.rollout?.find((m) => m.horizon === h)?.mse,
      })),
    ),
  )

  function openInspect(runId: string) {
    setId(runId)
    openTab("inspect")
  }

  return (
    <div className="space-y-5">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <div className="text-xs tracking-widest text-red-500">
            MODEL LAB / MWM-O + MWM-D
          </div>
          <h1 className="mt-1 text-2xl font-semibold tracking-tight">
            Algorithm Lab
          </h1>
          <p className="mt-1 text-sm muted">
            Observation & dynamics research · recorded experiments · research only
          </p>
        </div>
        <div className="text-right text-xs muted">
          <div>{all.length} completed runs</div>
          <div>{groups.length || "—"} protocols</div>
        </div>
      </header>

      <div className="flex flex-wrap gap-2 border-b border-border pb-2">
        {tabs.map((t) => (
          <button
            key={t}
            onClick={() => openTab(t, t === "batch" ? comparisonId : "")}
            className={
              "rounded-md px-3 py-2 text-sm capitalize " +
              (tab === t
                ? "bg-muted font-semibold"
                : "text-muted-foreground hover:text-foreground")
            }
          >
            {t === "live" ? "Live Training" : t === "batch" ? "Algorithm Comparison" : t === "train"
              ? "Train"
              : t === "compare"
                ? "Compare"
                : "Inspect"}
          </button>
        ))}
      </div>

      {tab === "live" ? <LiveTraining /> : null}

      {tab === "train" ? <AlgorithmJobs onInspect={(runId) => { const run = all.find(r => r.id === runId); if (run) setProtocol(run.protocol_id); setStrict(false); setAlgorithm("all"); openInspect(runId); void query.refetch() }} /> : null}

      {tab === "batch" ? <AlgorithmComparison key={comparisonId} initialGroup={comparisonId}/> : null}

      {tab === "compare" ? (
        <>
          {query.isPending ? <p className="text-sm">Loading experiments…</p> : null}
          {query.error ? (
            <p role="alert" className="text-sm text-red-500">
              {String(query.error)}
            </p>
          ) : null}
          {!query.isPending && !query.error && !all.length ? (
            <section className="panel p-5 text-sm muted">
              No completed dynamics experiments yet. Train a run first, or use{" "}
              <code className="text-xs">scripts/train_dynamics.py</code>.
            </section>
          ) : null}

          {family.length > 0 ? (
            <>
              <section className="panel p-5 space-y-4">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div>
                    <h2 className="font-semibold">Protocol comparison</h2>
                    <p className="mt-1 text-xs muted max-w-2xl">
                      Groups share recorded dataset, splits and observation
                      model. Strict mode matches recorded controls, not verified
                      file contents.
                    </p>
                  </div>
                  <select
                    aria-label="Protocol"
                    className="control"
                    value={active}
                    onChange={(e) => setProtocol(e.target.value)}
                  >
                    {groups.map((g) => (
                      <option key={g} value={g}>
                        {all
                          .find((r) => r.protocol_id === g)
                          ?.config.data?.split("/")
                          .pop() ?? "Dataset"}{" "}
                        · {all.filter((r) => r.protocol_id === g).length} runs ·{" "}
                        {g.slice(0, 8)}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="flex flex-wrap items-center gap-3">
                  <select
                    aria-label="Algorithm filter"
                    className="control"
                    value={algorithm}
                    onChange={(e) => setAlgorithm(e.target.value)}
                  >
                    {[
                      "all",
                      "mlp",
                      "residual",
                      "time_gated_residual",
                      "neural_ode",
                    ].map((a) => (
                      <option key={a} value={a}>
                        {a === "all" ? "All algorithms" : a}
                      </option>
                    ))}
                  </select>
                  <label className="flex items-center gap-2 text-xs">
                    <input
                      type="checkbox"
                      checked={strict}
                      onChange={(e) => setStrict(e.target.checked)}
                    />
                    Strict comparison
                  </label>
                  {strict ? (
                    <select
                      aria-label="Matched training settings"
                      className="control"
                      value={activeControl}
                      onChange={(e) => setControl(e.target.value)}
                    >
                      {controls.map((k) => {
                        const r = family.find((x) => x.control_id === k)
                        return (
                          <option key={k} value={k}>
                            {r?.config.epochs ?? "—"} ep · LR{" "}
                            {r?.config.lr ?? "—"} · λt{" "}
                            {r?.config.time_weight ?? 0} · λc{" "}
                            {r?.config.clinical_weight ?? 0} · {k.slice(0, 8)}
                          </option>
                        )
                      })}
                    </select>
                  ) : null}
                  <button
                    type="button"
                    className="text-xs muted underline-offset-2 hover:underline"
                    onClick={() => setShowControls((v) => !v)}
                  >
                    {showControls ? "Hide training cols" : "Show training cols"}
                  </button>
                </div>

                <p className="text-xs muted">
                  {runs.length} runs ·{" "}
                  {varying.length
                    ? "Different controls: " + varying.join(", ")
                    : "No recorded control differences"}
                  {!runs.length ? " · No matching runs" : ""}
                </p>

                <div className="overflow-x-auto rounded-md border border-border">
                  <table className="w-full text-xs text-left">
                    <thead className="bg-muted/50">
                      <tr>
                        {[
                          "Run",
                          "Algorithm",
                          "Gate / τ",
                          "Best ep",
                          "Latent MSE ↓",
                          "Zero-time ↓",
                          "TC30 ↓",
                          "TC90 ↓",
                          "TC180 ↓",
                          ...(showControls
                            ? [
                                "Params",
                                "Epochs",
                                "LR",
                                "λt",
                                "λc",
                                "Batch",
                                "Patience",
                                "Rollout",
                                "Seed",
                                "Device",
                              ]
                            : []),
                        ].map((v) => (
                          <th
                            key={v}
                            className="whitespace-nowrap px-3 py-2.5 font-medium"
                          >
                            {v}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {runs.map((r) => (
                        <tr
                          key={r.id}
                          className={
                            "border-t border-border " +
                            (selected?.id === r.id ? "bg-muted/40" : "")
                          }
                        >
                          <td className="px-3 py-2.5">
                            <button
                              className="font-medium underline-offset-2 hover:underline"
                              onClick={() => openInspect(r.id)}
                              title={r.id}
                            >
                              {shortRun(r.id)}
                            </button>
                          </td>
                          <td className="px-3 py-2.5">{r.algorithm.type}</td>
                          <td className="px-3 py-2.5">{gateLabel(r)}</td>
                          <td className="px-3 py-2.5">
                            {r.report.best_epoch ?? "—"}
                          </td>
                          <td className="px-3 py-2.5">
                            {fmt(r.report.test.mse)}
                          </td>
                          <td className="px-3 py-2.5">
                            {fmt(r.report.time_consistency?.zero_time_mse)}
                          </td>
                          {[30, 90, 180].map((d) => (
                            <td key={d} className="px-3 py-2.5">
                              {fmt(
                                r.report.time_consistency?.scenarios.find(
                                  (s) => s.days === d,
                                )?.mse,
                              )}
                            </td>
                          ))}
                          {showControls ? (
                            <>
                              <td className="px-3 py-2.5">
                                {r.config.parameters ?? "—"}
                              </td>
                              <td className="px-3 py-2.5">
                                {r.history[r.history.length - 1]?.epoch ?? "—"} /{" "}
                                {r.config.epochs ?? "—"}
                              </td>
                              <td className="px-3 py-2.5">
                                {r.config.lr ?? "—"}
                              </td>
                              <td className="px-3 py-2.5">
                                {r.config.time_weight ?? 0}
                              </td>
                              <td className="px-3 py-2.5">
                                {r.config.clinical_weight ?? 0}
                              </td>
                              <td className="px-3 py-2.5">
                                {r.config.batch_size ?? "—"}
                              </td>
                              <td className="px-3 py-2.5">
                                {r.config.patience ?? "—"}
                              </td>
                              <td className="px-3 py-2.5">
                                {r.config.rollout_steps ?? "—"}
                              </td>
                              <td className="px-3 py-2.5">
                                {r.config.seed ?? "—"}
                              </td>
                              <td className="px-3 py-2.5">
                                {r.config.device ?? "—"}
                              </td>
                            </>
                          ) : null}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>

              <section className="panel p-5 space-y-3">
                <div>
                  <h2 className="font-semibold">Multi-step latent MSE</h2>
                  <p className="mt-1 text-xs muted">
                    Visit-step horizons, not elapsed days. Click a run id above
                    to inspect.
                  </p>
                </div>
                <ResponsiveContainer width="100%" height={280}>
                  <LineChart data={data}>
                    <CartesianGrid vertical={false} stroke="var(--border)" />
                    <XAxis dataKey="horizon" />
                    <YAxis />
                    <Tooltip />
                    <Legend />
                    {runs.map((r, i) => (
                      <Line
                        key={r.id}
                        dataKey={r.id}
                        name={shortRun(r.id)}
                        stroke={colors[i % colors.length]}
                        dot={false}
                      />
                    ))}
                  </LineChart>
                </ResponsiveContainer>
              </section>
            </>
          ) : null}
        </>
      ) : null}

      {tab === "inspect" ? (
        <>
          {query.isPending ? <p className="text-sm">Loading…</p> : null}
          {!query.isPending && !selected ? (
            <section className="panel p-5 text-sm muted">
              No run to inspect. Complete a dynamics experiment first, then open
              it from Compare.
            </section>
          ) : null}

          {selected ? (
            <>
              <section className="panel p-5 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <h2 className="font-semibold">Run detail</h2>
                    <p className="mt-1 text-xs muted">
                      Time consistency origins:{" "}
                      {selected.report.time_consistency?.origins ?? "—"} · fixed
                      action, no new observations
                    </p>
                  </div>
                  <select
                    aria-label="Run"
                    className="control max-w-full"
                    value={selected.id}
                    onChange={(e) => setId(e.target.value)}
                  >
                    {runs.map((r) => (
                      <option key={r.id} value={r.id}>
                        {r.id} · {r.algorithm.type}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                  {[
                    ["Best epoch", selected.report.best_epoch ?? "—"],
                    ["Latent MSE", fmt(selected.report.test.mse)],
                    [
                      "Zero-time MSE",
                      fmt(selected.report.time_consistency?.zero_time_mse),
                    ],
                    [
                      "Algorithm",
                      `${selected.algorithm.type} · ${gateLabel(selected)}`,
                    ],
                  ].map(([label, value]) => (
                    <div
                      key={label}
                      className="rounded-md border border-border bg-muted/30 px-3 py-2.5"
                    >
                      <div className="text-[11px] muted">{label}</div>
                      <div className="mt-1 text-sm font-medium tabular-nums">
                        {value}
                      </div>
                    </div>
                  ))}
                </div>

                <div>
                  <h3 className="mb-2 text-sm font-semibold">Loss curves</h3>
                  <ResponsiveContainer width="100%" height={250}>
                    <LineChart data={selected.history}>
                      <XAxis dataKey="epoch" />
                      <YAxis />
                      <Tooltip />
                      <Legend />
                      <Line
                        dataKey="train_loss"
                        stroke="#64748b"
                        dot={false}
                      />
                      <Line dataKey="val_loss" stroke="#dc2626" dot={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>

                {selected.history.some(
                  (h) => h.train_clinical_loss !== undefined,
                ) ? (
                  <div>
                    <h3 className="text-sm font-semibold">
                      Clinical prediction loss · λ{" "}
                      {selected.config.clinical_weight ?? 0}
                    </h3>
                    <p className="mb-2 text-xs muted">
                      Unweighted normalized observed-entry MSE; zero when
                      disabled.
                    </p>
                    <ResponsiveContainer width="100%" height={220}>
                      <LineChart data={selected.history}>
                        <XAxis dataKey="epoch" />
                        <YAxis />
                        <Tooltip />
                        <Legend />
                        <Line
                          dataKey="train_clinical_loss"
                          stroke="#2563eb"
                          dot={false}
                        />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                ) : null}

                {selected.history.some(
                  (h) => h.train_time_loss !== undefined,
                ) ? (
                  <div>
                    <h3 className="text-sm font-semibold">
                      Time consistency loss · λ{" "}
                      {selected.config.time_weight ?? 0}
                    </h3>
                    <p className="mb-2 text-xs muted">
                      Unweighted temporal loss; zero when disabled. Validation
                      loss excludes regularization.
                    </p>
                    <ResponsiveContainer width="100%" height={220}>
                      <LineChart data={selected.history}>
                        <XAxis dataKey="epoch" />
                        <YAxis />
                        <Tooltip />
                        <Legend />
                        <Line
                          dataKey="train_time_loss"
                          stroke="#0d9488"
                          dot={false}
                        />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                ) : null}

                <div className="overflow-x-auto rounded-md border border-border">
                  <table className="w-full text-xs text-left">
                    <thead className="bg-muted/50">
                      <tr>
                        {[
                          "Clinical feature",
                          "Normalized RMSE",
                          "Raw MAE",
                          "Raw RMSE",
                          "Baseline MAE",
                          "Improvement",
                          "R²",
                          "Bias",
                          "Count",
                        ].map((v) => (
                          <th key={v} className="px-3 py-2 font-medium">
                            {v}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(
                        selected.report.test.per_feature ?? {},
                      ).map(([k, v]) => (
                        <tr key={k} className="border-t border-border">
                          <td className="px-3 py-2">{k}</td>
                          <td className="px-3 py-2">
                            {fmt(v.normalized_rmse)}
                          </td>
                          <td className="px-3 py-2">{fmt(v.mae)}</td>
                          <td className="px-3 py-2">{fmt(v.rmse)}</td>
                          <td className="px-3 py-2">{fmt(v.baseline_mae)}</td>
                          <td className="px-3 py-2">
                            {typeof v.mae_improvement === "number" &&
                            Number.isFinite(v.mae_improvement)
                              ? `${(100 * v.mae_improvement).toFixed(2)}%`
                              : "—"}
                          </td>
                          <td className="px-3 py-2">{fmt(v.r2)}</td>
                          <td className="px-3 py-2">{fmt(v.bias)}</td>
                          <td className="px-3 py-2">{v.count ?? "—"}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                <details>
                  <summary className="cursor-pointer text-sm">
                    Recorded configuration
                  </summary>
                  <pre className="mt-2 overflow-auto rounded-md bg-muted/50 p-3 text-xs">
                    {JSON.stringify(
                      {
                        protocol_id: selected.protocol_id,
                        control_id: selected.control_id,
                        config_id: selected.config_id,
                        config: selected.config,
                      },
                      null,
                      2,
                    )}
                  </pre>
                </details>
      </section>

              <StateEvolution
                key={selected.id}
                runId={selected.id}
                runIds={all.map((r) => r.id)}
              />
            </>
          ) : null}
        </>
      ) : null}
  </div>
  )
}
