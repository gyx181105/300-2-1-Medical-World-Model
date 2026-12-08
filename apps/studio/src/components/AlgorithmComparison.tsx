import { useEffect, useMemo, useRef, useState } from "react"
import { Link } from "react-router-dom"
import { useQuery } from "@tanstack/react-query"

const base = "/api/v1/algorithm-jobs"
const parameterInfo: Record<string,{label:string;help:string;min:number;max?:number;step:number|string}> = {
  epochs:{label:"Epochs",help:"Maximum training passes.",min:1,max:1000,step:1},
  batch_size:{label:"Batch size",help:"Patients per training batch.",min:1,max:512,step:1},
  lr:{label:"Learning rate",help:"Optimizer step scale (0 < LR ≤ 1).",min:0,max:1,step:"any"},
  patience:{label:"Early stopping patience",help:"Epochs without validation improvement.",min:1,max:1000,step:1},
  mask_ratio:{label:"Mask ratio",help:"Fraction of observed values hidden during training (0–1, exclusive).",min:0,max:1,step:"any"},
  rollout_steps:{label:"Rollout steps",help:"Prediction horizons used in training.",min:1,max:20,step:1},
  clinical_weight:{label:"Clinical loss weight",help:"Weight of decoded clinical prediction error.",min:0,step:"any"},
  time_weight:{label:"Time consistency weight",help:"Weight of temporal consistency penalty.",min:0,step:"any"},
  tau_days:{label:"Gate time scale (days)",help:"Time scale of the exponential residual gate.",min:0,max:3650,step:"any"},
  step_days:{label:"ODE integration step (days)",help:"Maximum numerical integration step.",min:0,max:3650,step:"any"},
}
const algorithms = ["mlp", "residual", "time_gated_residual", "neural_ode"]
type Stage = "observation" | "dynamics"
type Job = {
  id: string
  comparison_id: string
  kind?: string
  status: string
  created_at?: string
  epoch?: number
  max_epochs?: number
  error?: string
  report_id?: string
  depends_on?: string
  config: {
    data?: string
    algorithm?: string
    encoder?: string
    decoder?: string
    run?: string
    stage?: string
  }
}

const LIVE_STATUSES = ["running", "stopping", "queued", "unknown"] as const

function isLive(status: string) {
  return (LIVE_STATUSES as readonly string[]).includes(status)
}

function pickLiveJob(jobs: Job[]) {
  return (
    jobs.find((j) => j.status === "running" || j.status === "stopping") ??
    jobs.find((j) => j.status === "queued" || j.status === "unknown") ??
    null
  )
}

function shortId(id: string) {
  return id.length > 18 ? id.slice(0, 8) + "…" + id.slice(-6) : id
}

async function api<T>(path: string, body?: unknown): Promise<T> {
  const r = await fetch(
    base + path,
    body === undefined
      ? { cache: "no-store" }
      : {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        },
  )
  if (!r.ok) throw new Error(await r.text())
  return r.json()
}

function reportsPath(
  reportIds: string[],
  stage: Stage = "dynamics",
  comparisonId?: string,
) {
  const ids = [...new Set(reportIds.filter(Boolean))].slice(0, 6)
  const params = new URLSearchParams({ tab: stage })
  if (ids.length === 1) params.set("report", ids[0])
  if (ids.length > 1) params.set("reports", ids.join(","))
  if (comparisonId) params.set("comparison", comparisonId)
  return `/benchmark?${params.toString()}`
}

function jobLabel(job: Job) {
  if (job.kind === "benchmark") return "validation"
  if (job.config.stage === "observation") {
    return `${job.config.encoder?.toUpperCase() ?? "?"} + ${job.config.decoder?.toUpperCase() ?? "?"}`
  }
  return job.config.algorithm?.replaceAll("_", " ") ?? job.id
}

function comparisonStage(jobs: Job[]): Stage {
  const train = jobs.find((j) => j.kind !== "benchmark")
  return train?.config.stage === "observation" ? "observation" : "dynamics"
}

export default function AlgorithmComparison({
  initialGroup = "",
}: {
  initialGroup?: string
}) {
  const sources = useQuery({
    queryKey: ["comparison-sources"],
    queryFn: () =>
      api<{ datasets: string[]; runs: { id: string; stage: string; encoder?: {type?:string}; decoder?: {type?:string}; checkpoint_modified_at?:string }[] }>(
        "/benchmark/sources",
      ),
  })
  const jobs = useQuery({
    queryKey: ["comparison-jobs"],
    queryFn: () => api<{ jobs: Job[] }>("/comparison/jobs"),
    refetchInterval: 2000,
  })

  const [view, setView] = useState<"new" | "matrix">(
    initialGroup ? "matrix" : "new",
  )
  const [data, setData] = useState("")
  const [obs, setObs] = useState("")
  const [stage, setStage] = useState<Stage>("observation")
  const [encoders, setEncoders] = useState(["gru", "lstm", "mlp"])
  const [decoders, setDecoders] = useState(["mlp", "linear"])
  const [chosen, setChosen] = useState(algorithms)
  const [config, setConfig] = useState({
    mask_ratio: 0.2,
    epochs: 100,
    batch_size: 32,
    lr: 0.001,
    patience: 15,
    rollout_steps: 3,
    clinical_weight: 0.1,
    time_weight: 0,
    tau_days: 30,
    step_days: 30,
  })
  const [device, setDevice] = useState("auto")
  const [group, setGroup] = useState(initialGroup)
  const [matrixStage, setMatrixStage] = useState<Stage | "">("")
  const [selected, setSelected] = useState("")
  const [followLive, setFollowLive] = useState(true)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState("")
  const logRef = useRef<HTMLPreElement>(null)

  function selectLog(jobId: string, follow = false) {
    setFollowLive(follow)
    setSelected(jobId)
  }

  const datasets = sources.data?.datasets ?? []
  const observations = (sources.data?.runs ?? []).filter(
    (r) => r.stage === "observation",
  )
  const activeData = datasets.includes(data) ? data : (datasets[0] ?? "")
  const activeObs = observations.some((r) => r.id === obs)
    ? obs
    : (observations[0]?.id ?? "")
  const all = jobs.data?.jobs ?? []
  const count =
    stage === "observation" ? encoders.length * decoders.length : chosen.length

  const byGroup = useMemo(() => {
    const map = new Map<string, Job[]>()
    for (const job of all) {
      const list = map.get(job.comparison_id) ?? []
      list.push(job)
      map.set(job.comparison_id, list)
    }
    return map
  }, [all])

  const groupStages = useMemo(() => {
    const map = new Map<string, Stage>()
    for (const [id, list] of byGroup) map.set(id, comparisonStage(list))
    return map
  }, [byGroup])

  const resolvedMatrixStage: Stage =
    matrixStage ||
    (group && groupStages.get(group)) ||
    [...groupStages.values()][0] ||
    "dynamics"

  const groups = [...byGroup.keys()].filter(
    (id) => groupStages.get(id) === resolvedMatrixStage,
  )
  const activeGroup = groups.includes(group) ? group : groups[0]
  const rows = activeGroup ? (byGroup.get(activeGroup) ?? []) : []
  const completedReports = rows
    .filter((j) => j.kind === "benchmark" && j.status === "completed")
    .map((j) => ({
      id: j.report_id ?? j.id,
      stage: (j.config.stage === "observation"
        ? "observation"
        : "dynamics") as Stage,
    }))
  const completedIds = completedReports.map((r) => r.id)
  const openStage = completedReports[0]?.stage ?? resolvedMatrixStage
  const openHref = completedIds.length
    ? reportsPath(completedIds, openStage, activeGroup)
    : ""

  const liveJob = useMemo(() => pickLiveJob(rows), [rows])
  const selectedJob =
    rows.find((j) => j.id === selected) ??
    all.find((j) => j.id === selected) ??
    null

  const log = useQuery({
    queryKey: ["comparison-log", selected],
    queryFn: () => api<{ log: string }>("/" + selected + "/log"),
    enabled: !!selected,
    refetchInterval: 2000,
  })

  const showEvalReport =
    !!selectedJob &&
    selectedJob.kind === "benchmark" &&
    selectedJob.status === "completed"

  const metrics = useQuery({
    queryKey: ["comparison-metrics", selected],
    queryFn: () =>
      api<{
        job: Job
        report: Record<string, unknown> | null
      }>("/" + selected + "/metrics"),
    enabled: showEvalReport,
  })

  useEffect(() => {
    if (!followLive || !liveJob) return
    if (selected !== liveJob.id) setSelected(liveJob.id)
    if (liveJob.comparison_id && liveJob.comparison_id !== group) {
      setGroup(liveJob.comparison_id)
      setMatrixStage(groupStages.get(liveJob.comparison_id) ?? "")
    }
  }, [followLive, liveJob, selected, group, groupStages])

  useEffect(() => {
    const el = logRef.current
    if (!el) return
    el.scrollTop = el.scrollHeight
  }, [log.data?.log])

  async function submit() {
    setBusy(true)
    setError("")
    try {
      const result = await api<{ comparison_id: string }>("/comparison/create", {
        ...config,
        stage,
        encoders,
        decoders,
        algorithms: chosen,
        data: activeData,
        observation: activeObs,
        device,
      })
      setMatrixStage(stage)
      setGroup(result.comparison_id)
      setFollowLive(true)
      setSelected("")
      setView("matrix")
      await jobs.refetch()
    } catch (e) {
      setError(String(e))
    } finally {
      setBusy(false)
    }
  }

  const activeBlocked = all.some((j) => isLive(j.status))
  const completed = rows.filter(j => j.status === "completed").length
  const running = rows.filter(j => ["running","stopping"].includes(j.status)).length
  const queued = rows.filter(j => j.status === "queued").length
  const other = rows.length - completed - running - queued
  const progress = rows.length ? Math.round(100 * completed / rows.length) : 0
  const validConfig = Object.entries(config).every(([k,v]) => {
    if (!Number.isFinite(v)) return false
    if (["epochs","patience","batch_size","rollout_steps"].includes(k)) return Number.isInteger(v) && v >= 1 && v <= (k==="batch_size"?512:k==="rollout_steps"?20:1000)
    if(k==="mask_ratio") return v>0 && v<1
    if(k==="lr") return v>0 && v<=1
    if(k==="tau_days"||k==="step_days") return v>0 && v<=3650
    return v>=0
  })

  return (
    <div className="space-y-4">
      <header className="space-y-3">
        <div>
          <h2 className="font-semibold">Controlled Algorithm Comparison</h2>
          <p className="mt-1 text-xs muted">
            New comparison configures and launches jobs. Experiment matrix tracks
            progress and opens Benchmark Center. Research only.
          </p>
        </div>
        <div className="flex flex-wrap gap-2 border-b border-border pb-2">
          {(
            [
              ["new", "New comparison"],
              ["matrix", "Experiment matrix"],
            ] as const
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              aria-current={view === id ? "page" : undefined}
              onClick={() => setView(id)}
              className={
                "rounded-md px-3 py-2 text-sm " +
                (view === id
                  ? "bg-muted font-semibold"
                  : "text-muted-foreground hover:text-foreground")
              }
            >
              {label}
            </button>
          ))}
        </div>
      </header>

      {view === "new" ? (
        <section className="panel space-y-4 p-5">
          <div className="grid gap-3 sm:grid-cols-2">
            {(["observation", "dynamics"] as const).map((v) => (
              <button
                key={v}
                type="button"
                aria-pressed={stage === v}
                className={
                  "rounded-lg border p-4 text-left " +
                  (stage === v
                    ? "border-current bg-muted"
                    : "border-border")
                }
                onClick={() => setStage(v)}
              >
                <div className="font-semibold">
                  {v === "observation" ? "Observation" : "Dynamics"}
                </div>
                <div className="mt-1 text-xs muted">
                  {v === "observation"
                    ? "Compare encoder and decoder combinations"
                    : "Compare disease evolution algorithms"}
                </div>
              </button>
            ))}
          </div>

          <h3 className="text-sm font-semibold">1. Data and model</h3>
          <div className="grid gap-3 md:grid-cols-2">
            <label>
              Dataset
              <select
                className="control w-full"
                value={activeData}
                onChange={(e) => setData(e.target.value)}
              >
                {datasets.map((d) => (
                  <option key={d}>{d}</option>
                ))}
              </select>
            </label>
            {stage === "dynamics" ? (
              <label>
                Frozen Observation
                <select
                  className="control w-full"
                  value={activeObs}
                  onChange={(e) => setObs(e.target.value)}
                >
                  {observations.map((o) => (
                    <option key={o.id} value={o.id}>{[o.encoder?.type?.toUpperCase(),o.decoder?.type?.toUpperCase()].filter(Boolean).join(" + ") || "Observation"} · {o.id}{o.checkpoint_modified_at ? " · "+new Date(o.checkpoint_modified_at).toLocaleDateString() : ""}</option>
                  ))}
                </select>
                <span className="text-xs muted">
                  Shared fixed encoder and decoder.
                </span>
              </label>
            ) : null}
          </div>

          <h3 className="text-sm font-semibold">2. Training settings</h3>
          <div className="grid gap-3 md:grid-cols-3">
            {Object.entries(config)
              .filter(([k]) =>
                stage === "observation"
                  ? ["epochs", "batch_size", "lr", "patience", "mask_ratio"].includes(
                      k,
                    )
                  : k !== "mask_ratio",
              )
              .map(([k, v]) => (
                <label key={k} className="text-sm">
                  {parameterInfo[k]?.label ?? k.replaceAll("_", " ")}
                  <input
                    className="control w-full"
                    type="number"
                    step={parameterInfo[k]?.step ?? "any"}
                    min={parameterInfo[k]?.min ?? 0}
                    max={parameterInfo[k]?.max}
                    value={v}
                    onChange={(e) =>
                      setConfig((c) => ({
                        ...c,
                        [k]: Number(e.target.value),
                      }))
                    }
                  />
                  <span className="block text-xs muted mt-1">{parameterInfo[k]?.help}</span>
                </label>
              ))}
            <label>
              Device
              <select
                className="control w-full"
                value={device}
                onChange={(e) => setDevice(e.target.value)}
              >
                {["auto", "cpu", "mps", "cuda"].map((d) => (
                  <option key={d}>{d}</option>
                ))}
              </select>
            </label>
          </div>

          <h3 className="text-sm font-semibold">3. Select architectures</h3>
          {stage === "observation" ? (
            <div className="grid gap-3 sm:grid-cols-2">
              {(
                [
                  {
                    title: "Encoder",
                    values: ["gru", "lstm", "mlp"],
                    selected: encoders,
                    set: setEncoders,
                  },
                  {
                    title: "Decoder",
                    values: ["mlp", "linear"],
                    selected: decoders,
                    set: setDecoders,
                  },
                ] as const
              ).map((g) => (
                <div
                  key={g.title}
                  className="space-y-2 rounded-lg border border-border p-3"
                >
                  <h4 className="font-medium">{g.title}</h4>
                  {g.values.map((v) => (
                    <label key={v} className="flex items-center gap-2 p-2">
                      <input
                        type="checkbox"
                        checked={g.selected.includes(v)}
                        onChange={(e) =>
                          g.set((old) =>
                            e.target.checked
                              ? [...old, v]
                              : old.filter((x) => x !== v),
                          )
                        }
                      />
                      {v.toUpperCase()}
                    </label>
                  ))}
                </div>
              ))}
            </div>
          ) : (
            <div className="grid gap-2 sm:grid-cols-2">
              {algorithms.map((a) => (
                <label
                  key={a}
                  className="flex gap-2 rounded-md border border-border p-3"
                >
                  <input
                    type="checkbox"
                    checked={chosen.includes(a)}
                    onChange={(e) =>
                      setChosen((c) =>
                        e.target.checked
                          ? [...c, a]
                          : c.filter((x) => x !== a),
                      )
                    }
                  />
                  {a.replaceAll("_", " ")}
                </label>
              ))}
            </div>
          )}

          <div className="space-y-2 rounded-lg border border-border p-3">
            <h3 className="text-sm font-semibold">Experiment preview</h3>
            <div className="flex flex-wrap gap-2">
              {(stage === "observation"
                ? encoders.flatMap((e) =>
                    decoders.map((d) => e.toUpperCase() + " + " + d.toUpperCase()),
                  )
                : chosen
              ).map((v) => (
                <span
                  key={v}
                  className="rounded border border-border px-2 py-1 text-xs"
                >
                  {v}
                </span>
              ))}
            </div>
          </div>

          <p className="text-xs muted">
            {count} training jobs + {count} validation jobs · sequential
            execution
          </p>
          <div className="flex flex-wrap items-center gap-3">
            <button
              className="control"
              disabled={
                busy || !validConfig || sources.isPending || jobs.isPending || !!sources.error || !!jobs.error ||
                count < 2 ||
                !activeData ||
                (stage === "dynamics" && !activeObs) ||
                activeBlocked
              }
              onClick={() => void submit()}
            >
              Run comparison ({count})
            </button>
            {activeBlocked ? (
              <button
                type="button"
                className="control"
                onClick={() => {const live=pickLiveJob(all); if(live){setGroup(live.comparison_id);setMatrixStage(groupStages.get(live.comparison_id)??"");setFollowLive(true);setSelected(live.id)} setView("matrix")}}
              >
                View active Experiment matrix
              </button>
            ) : null}
          </div>
          {!validConfig && <p role="alert" className="text-xs text-red-500">Check parameter ranges: positive integer epochs, batch size, patience and rollout; mask ratio between 0 and 1; learning rate above 0 and at most 1.</p>}
          {(error || sources.error || jobs.error) && (
            <p role="alert">
              {error || String(sources.error || jobs.error)}
            </p>
          )}
        </section>
      ) : (
        <>
          <section className="panel space-y-3 overflow-x-auto p-5">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="font-semibold">Experiment matrix</h2>
                <p className="mt-1 text-xs muted">
                  Process monitor for comparison batches. Formal ranking stays in
                  Benchmark Center.
                </p>
              </div>
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  className="control"
                  onClick={() => setView("new")}
                >
                  New comparison
                </button>
                {openHref ? (
                  <Link className="control" to={openHref}>
                    Open in Benchmark Center ({completedIds.length})
                  </Link>
                ) : null}
              </div>
            </div>

            <div className="flex flex-wrap gap-2">
              {(["observation", "dynamics"] as const).map((v) => (
                <button
                  key={v}
                  type="button"
                  aria-pressed={resolvedMatrixStage === v}
                  className={
                    "rounded-md px-3 py-1.5 text-xs " +
                    (resolvedMatrixStage === v
                      ? "bg-muted font-semibold"
                      : "text-muted-foreground hover:bg-muted/50")
                  }
                  onClick={() => {
                    setMatrixStage(v)
                    setGroup("")
                    setFollowLive(false)
                    setSelected("")
                  }}
                >
                  {v === "observation" ? "Observation" : "Dynamics"} ·{" "}
                  {[...groupStages.values()].filter((s) => s === v).length}
                </button>
              ))}
            </div>

            {groups.length ? (
              <select
                className="control"
                value={activeGroup ?? ""}
                onChange={(e) => {
                  setGroup(e.target.value)
                  setFollowLive(false)
                  setSelected("")
                }}
              >
                {groups.map((g) => {
                  const trainJobs = (byGroup.get(g) ?? []).filter(
                    (j) => j.kind !== "benchmark",
                  )
                  const done = (byGroup.get(g) ?? []).filter(
                    (j) =>
                      j.kind === "benchmark" && j.status === "completed",
                  ).length
                  return (
                    <option key={g} value={g}>
                      {resolvedMatrixStage === "observation" ? "Observation" : "Dynamics"} · {trainJobs[0]?.created_at ? new Date(trainJobs[0].created_at).toLocaleString() : shortId(g)} · {trainJobs.length} runs · {done} reports
                    </option>
                  )
                })}
              </select>
            ) : (
              <p className="text-sm muted">
                No {resolvedMatrixStage} comparison batches yet.{" "}
                <button
                  type="button"
                  className="underline underline-offset-2"
                  onClick={() => {
                    setStage(resolvedMatrixStage)
                    setView("new")
                  }}
                >
                  Create one
                </button>
              </p>
            )}

            {!!rows.length && <div className="space-y-3">
              <div className="grid grid-cols-2 gap-2 md:grid-cols-5">
                {[["Total",rows.length],["Completed",completed],["Running",running],["Queued",queued],["Other / failed",other]].map(([label,value])=><div key={label} className="rounded-lg border border-border p-3"><div className="text-xs muted">{label}</div><div className="mt-1 text-xl font-semibold tabular-nums">{value}</div></div>)}
              </div>
              <div className="flex justify-between text-xs muted"><span>Completed jobs</span><span>{progress}%</span></div>
              <progress className="w-full h-2 accent-slate-500" value={completed} max={rows.length} aria-label="Completed jobs"/>
            </div>}
            {!!rows.length && (
              <table className="w-full text-left text-xs">
                <thead>
                  <tr>
                    {[
                      "Architecture",
                      "Training",
                      "Epoch",
                      "Validation",
                      "Report",
                      "Logs",
                    ].map((k) => (
                      <th key={k} className="p-2">
                        {k}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {rows
                    .filter((j) => j.kind !== "benchmark")
                    .map((j) => {
                      const b = rows.find((v) => v.depends_on === j.id)
                      const reportId = b?.report_id ?? b?.id
                      const reportStage: Stage =
                        b?.config.stage === "observation"
                          ? "observation"
                          : "dynamics"
                      const href =
                        reportId && b?.status === "completed"
                          ? reportsPath(
                              [reportId],
                              reportStage,
                              activeGroup,
                            )
                          : ""
                      const watching =
                        selected === j.id || selected === b?.id
                      return (
                        <tr
                          key={j.id}
                          className={
                            "border-t border-border " +
                            (watching ? "bg-muted/40" : "")
                          }
                        >
                          <td className="p-2">{jobLabel(j)}</td>
                          <td>
                            {j.status}
                            {j.status === "running" ? " · live" : ""}
                          </td>
                          <td>
                            {j.epoch ?? 0}/{j.max_epochs ?? "—"}
                          </td>
                          <td>
                            {b?.status ?? "—"}
                            {b?.status === "running" ? " · live" : ""}
                          </td>
                          <td className="break-all">
                            {href ? (
                              <Link
                                className="text-[#5445de] underline-offset-2 hover:underline"
                                to={href}
                              >
                                {jobLabel(j)} · Validation
                              </Link>
                            ) : (
                              "—"
                            )}
                            {(j.error || b?.error) && (
                              <p role="alert">{j.error || b?.error}</p>
                            )}
                          </td>
                          <td className="flex flex-wrap gap-2">
                            <button
                              className="control"
                              onClick={() => selectLog(j.id)}
                            >
                              Train log
                            </button>
                            {b ? (
                              <button
                                className="control"
                                onClick={() => selectLog(b.id)}
                              >
                                Eval log
                              </button>
                            ) : null}
                            {href ? (
                              <Link className="control" to={href}>
                                View Report
                              </Link>
                            ) : null}
                          </td>
                        </tr>
                      )
                    })}
                </tbody>
              </table>
            )}
            <p className="text-xs muted">
              Matrix is filtered by stage so Observation and Dynamics batches
              stay separate. Opening Benchmark Center preselects completed
              reports from this comparison (up to 6).
            </p>
          </section>

          <section className="panel flex min-h-[16rem] flex-col overflow-hidden">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-border px-5 py-3">
              <h3 className="text-sm font-semibold">
                {showEvalReport ? "Eval report" : "Live log"}
                {selectedJob ? (
                  <span className="ml-2 font-normal muted">
                    · {selectedJob.kind === "benchmark" ? "eval" : "train"} ·{" "}
                    {jobLabel(selectedJob)} · {shortId(selected)} ·{" "}
                    {selectedJob.status}
                  </span>
                ) : null}
              </h3>
              <div className="flex flex-wrap gap-2">
                {showEvalReport && selectedJob.report_id ? (
                  <Link
                    className="control"
                    to={reportsPath(
                      [selectedJob.report_id],
                      selectedJob.config.stage === "observation"
                        ? "observation"
                        : "dynamics",
                      activeGroup,
                    )}
                  >
                    Open in Benchmark
                  </Link>
                ) : null}
                {liveJob && (!followLive || selected !== liveJob.id) ? (
                  <button
                    type="button"
                    className="control"
                    onClick={() => selectLog(liveJob.id, true)}
                  >
                    Follow live job
                  </button>
                ) : null}
                {followLive && liveJob ? (
                  <span className="self-center text-xs muted">
                    Auto-following {liveJob.status} job
                  </span>
                ) : null}
              </div>
            </div>

            {showEvalReport ? (
              <div className="space-y-3 p-4">
                <p className="text-xs muted">
                  Eval log is only the benchmark process stdout (usually a file
                  path). Below is the written validation report content.
                </p>
                {metrics.isPending ? (
                  <p className="text-sm muted">Loading report…</p>
                ) : null}
                {metrics.error ? (
                  <p role="alert" className="text-sm">
                    {String(metrics.error)}
                  </p>
                ) : null}
                {metrics.data?.report ? (
                  <EvalReportSummary report={metrics.data.report} />
                ) : !metrics.isPending && !metrics.error ? (
                  <p className="text-sm muted">
                    Report file not found for {selectedJob.report_id ?? selected}.
                  </p>
                ) : null}
                <details>
                  <summary className="cursor-pointer text-xs muted">
                    Process stdout
                  </summary>
                  <pre className="mt-2 max-h-40 overflow-auto whitespace-pre-wrap text-[11px] leading-relaxed">
                    {log.data?.log || "No process output."}
                  </pre>
                </details>
                <details>
                  <summary className="cursor-pointer text-xs muted">
                    Full report JSON
                  </summary>
                  <pre className="mt-2 max-h-80 overflow-auto whitespace-pre-wrap break-all text-[11px] leading-relaxed">
                    {JSON.stringify(metrics.data?.report ?? {}, null, 2)}
                  </pre>
                </details>
              </div>
            ) : (
              <pre
                ref={logRef}
                className="max-h-[28rem] min-h-[14rem] flex-1 overflow-auto whitespace-pre-wrap p-4 text-[11px] leading-relaxed"
              >
                {selected
                  ? log.data?.log ||
                    (selectedJob && isLive(selectedJob.status)
                      ? "Waiting for output…"
                      : "No log output yet.")
                  : liveJob
                    ? "Connecting to live job…"
                    : "No active job. Start a comparison or open a Train/Eval log."}
              </pre>
            )}
            {log.error && !showEvalReport ? (
              <p className="border-t border-border px-5 py-2 text-xs" role="alert">
                {String(log.error)}
              </p>
            ) : null}
          </section>
        </>
      )}
    </div>
  )
}

function fmtMetric(v: unknown) {
  return typeof v === "number" && Number.isFinite(v) ? v.toPrecision(5) : "—"
}

function pctMetric(v: unknown) {
  return typeof v === "number" && Number.isFinite(v)
    ? (v * 100).toFixed(2) + "%"
    : "—"
}

function EvalReportSummary({ report }: { report: Record<string, unknown> }) {
  const stage =
    report.model === "MWM-O"
      ? "observation"
      : report.model === "MWM-D"
        ? "dynamics"
        : "unknown"
  const metrics = (report.metrics ?? {}) as Record<string, unknown>
  const obsRows = Object.entries(metrics)
    .filter(([, row]) => row && typeof row === "object" && "mse" in row)
    .filter(([key]) => Number.isFinite(Number(key)))
    .sort((a, b) => Number(a[0]) - Number(b[0])) as Array<
    [string, Record<string, unknown>]
  >
  const rollout = (
    Array.isArray(metrics.rollout) ? metrics.rollout : []
  ) as Record<string, unknown>[]

  return (
    <div className="space-y-3">
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {[
          ["Model", String(report.model ?? "—")],
          ["Split", String(report.split ?? "—")],
          ["Best epoch", String(report.best_epoch ?? "—")],
          [
            "Run",
            typeof report.run === "string" ? shortId(report.run) : "—",
          ],
        ].map(([label, value]) => (
          <div key={label} className="rounded-md border border-border p-3">
            <div className="text-[11px] muted">{label}</div>
            <div className="mt-1 text-sm font-medium tabular-nums">{value}</div>
          </div>
        ))}
      </div>

      {stage === "observation" && obsRows.length ? (
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr>
                {["Mask", "MSE", "Baseline", "Gain", "Masked targets"].map(
                  (h) => (
                    <th key={h} className="p-2">
                      {h}
                    </th>
                  ),
                )}
              </tr>
            </thead>
            <tbody>
              {obsRows.map(([mask, row]) => (
                <tr key={mask} className="border-t border-border">
                  <td className="p-2">{Number(mask) * 100}%</td>
                  <td className="p-2">{fmtMetric(row.mse)}</td>
                  <td className="p-2">{fmtMetric(row.baseline_mse)}</td>
                  <td className="p-2">{pctMetric(row.improvement)}</td>
                  <td className="p-2">{String(row.masked_count ?? "—")}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : null}

      {stage === "dynamics" && rollout.length ? (
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr>
                {["Horizon", "Latent MSE", "Baseline MSE", "Gain"].map((h) => (
                  <th key={h} className="p-2">
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rollout.map((row) => (
                <tr
                  key={String(row.horizon)}
                  className="border-t border-border"
                >
                  <td className="p-2">T+{String(row.horizon)}</td>
                  <td className="p-2">{fmtMetric(row.mse)}</td>
                  <td className="p-2">{fmtMetric(row.baseline_mse)}</td>
                  <td className="p-2">{pctMetric(row.improvement)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : null}
    </div>
  )
}
