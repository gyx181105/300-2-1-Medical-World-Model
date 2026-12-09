import { useEffect, useRef, useState, type ReactNode } from "react"
import { useQuery, useQueryClient } from "@tanstack/react-query"

import { LineChart, Line, XAxis, YAxis, Tooltip, Legend, ResponsiveContainer } from "recharts"

const base = "/api/v1/algorithm-jobs"

type Job = {
  id: string
  status: string
  epoch?: number
  max_epochs?: number
  config: Record<string, unknown>
}

async function request<T>(
  path: string,
  body?: unknown,
  method?: "POST" | "DELETE",
): Promise<T> {
  const res = await fetch(
    base + path,
    method === "DELETE"
      ? { method: "DELETE", cache: "no-store" }
      : body === undefined
        ? { cache: "no-store" }
        : {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
          },
  )
  if (!res.ok) throw new Error(await res.text())
  return res.json() as Promise<T>
}

const statusClass: Record<string, string> = {
  created: "bg-muted text-muted-foreground",
  running: "bg-amber-500/15 text-amber-700 dark:text-amber-400",
  stopping: "bg-amber-500/15 text-amber-700 dark:text-amber-400",
  completed: "bg-emerald-500/15 text-emerald-700 dark:text-emerald-400",
  failed: "bg-red-500/15 text-red-600 dark:text-red-400",
  unknown: "bg-muted text-muted-foreground",
}

function shortId(id: string) {
  const parts = id.split("-")
  return parts.length > 1 ? parts.at(-1)!.slice(0, 12) : id.slice(0, 12)
}

function Field({
  label,
  hint,
  children,
}: {
  label: string
  hint?: string
  children: ReactNode
}) {
  return (
    <label className="grid gap-1.5 text-xs">
      <span className="font-medium text-foreground/80">{label}</span>
      {children}
      {hint ? <span className="muted leading-snug">{hint}</span> : null}
    </label>
  )
}

export default function AlgorithmJobs({ onInspect }: { onInspect?: (id: string) => void }) {
  const client = useQueryClient()
  const [config, setConfig] = useState({
    stage: "dynamics",
    encoder: "gru",
    decoder: "mlp",
    mask_ratio: 0.2,
    algorithm: "mlp",
    gate: "exponential",
    tau_days: 30,
    step_days: 30,
    time_weight: 0,
    clinical_weight: 0,
    epochs: 100,
    batch_size: 32,
    lr: 0.001,
    patience: 15,
    rollout_steps: 3,
    device: "auto",
    data: "msp-v01",
    observation: "",
    temporal_features: false,
    temporal_window: 3,
    temporal_projection_dim: 128,
    temporal_fusion: "gated",
    temporal_normalization: "train_zscore",
    temporal_validity_mask: true,
    temporal_groups: {
      elapsed_time: true,
      state_change: true,
      historical_trend: true,
      observation_age: true,
      treatment_history: true,
    },
    num_heads: 4,
    num_layers: 2,
    ffn_dim: 256,
  })
  const [selected, setSelected] = useState("")
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState("")
  const [advanced, setAdvanced] = useState(false)
  const logRef = useRef<HTMLPreElement>(null)

  const registry = useQuery({
    queryKey: ["algorithm-registry"],
    queryFn: () =>
      request<{
        algorithms: string[]
        gates: string[]
        encoders: string[]
        decoders: string[]
      }>("/registry"),
  })
  const jobs = useQuery({
    queryKey: ["algorithm-jobs"],
    queryFn: () => request<{ jobs: Job[] }>(""),
    refetchInterval: 2000,
  })
  const observations = useQuery({
    queryKey: ["observation-artifacts"],
    queryFn: () => request<{ runs: { id: string; config: { treatment_alignment?: string; data?: string }; report: { best_epoch?: number; test?: Record<string, unknown> } }[] }>("/observations"),
    refetchInterval: 3000,
  })
  const metrics = useQuery({
    queryKey: ["job-metrics", selected],
    queryFn: () => request<{ job: Job; history: { epoch: number; train_loss: number; val_loss: number; train_clinical_loss?: number }[]; report: Record<string, unknown> | null }>("/" + selected + "/metrics"),
    enabled: !!selected,
    refetchInterval: 2000,
  })
  const log = useQuery({
    queryKey: ["algorithm-log", selected],
    queryFn: () => request<{ job: Job; log: string }>("/" + selected + "/log"),
    enabled: !!selected,
    refetchInterval: 2000,
  })

  useEffect(() => {
    if (!selected && jobs.data?.jobs[0]) setSelected(jobs.data.jobs[0].id)
  }, [jobs.data, selected])

  useEffect(() => {
    const el = logRef.current
    if (!el) return
    el.scrollTop = el.scrollHeight
  }, [log.data?.log])

  async function action(path: string, body: unknown) {
    setBusy(true)
    setError("")
    try {
      const job = await request<Job>(path, body)
      setSelected(job.id)
      await client.invalidateQueries({ queryKey: ["algorithm-jobs"] })
      await client.invalidateQueries({ queryKey: ["algorithm-log"] })
    } catch (e) {
      setError(String(e))
    } finally {
      setBusy(false)
    }
  }

  async function remove(jobId: string) {
    if (!window.confirm(`Delete job ${shortId(jobId)} and its local artifacts?`))
      return
    setBusy(true)
    setError("")
    try {
      await request<{ id: string; deleted: boolean }>("/" + jobId, undefined, "DELETE")
      if (selected === jobId) setSelected("")
      await client.invalidateQueries({ queryKey: ["algorithm-jobs"] })
      await client.invalidateQueries({ queryKey: ["algorithm-log"] })
      await client.invalidateQueries({ queryKey: ["dynamics-experiments"] })
    } catch (e) {
      setError(String(e))
    } finally {
      setBusy(false)
    }
  }

  const dynamics = config.stage === "dynamics"
  const gated = dynamics && config.algorithm === "time_gated_residual"
  const ode = dynamics && config.algorithm === "neural_ode"
  const active = jobs.data?.jobs.find((j) => j.status === "running")
  const temporalGroupDims: Record<keyof typeof config.temporal_groups, number> = {
    elapsed_time: 1,
    state_change: 20,
    historical_trend: 20,
    observation_age: 10,
    treatment_history: 2,
  }
  const temporalEnabledCount = (
    Object.entries(config.temporal_groups) as [keyof typeof config.temporal_groups, boolean][]
  ).reduce((sum, [key, on]) => sum + (on ? temporalGroupDims[key] : 0), 0)
  const canEnableTemporal =
    config.stage === "observation" && config.encoder === "transformer"

  return (
    <div className="flex flex-col gap-4">
      <section className="panel min-w-0 p-5 space-y-5">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h2 className="font-semibold">New experiment</h2>
            <p className="mt-1 text-xs muted">
              Local single-worker · one active job · artifact IDs under{" "}
              <code className="text-[11px]">artifacts/</code>
            </p>
          </div>
          {active ? (
            <span className="rounded-full bg-amber-500/15 px-2.5 py-1 text-[11px] font-medium text-amber-700 dark:text-amber-400">
              Running · {shortId(active.id)}
            </span>
          ) : null}
        </div>

        <form
          className="space-y-5"
          onSubmit={(e) => {
            e.preventDefault()
            if (config.temporal_features) {
              if (!canEnableTemporal) {
                setError("Temporal enhancement requires observation + transformer")
                return
              }
              if (temporalEnabledCount < 1) {
                setError("Enable at least one temporal feature group")
                return
              }
              if (config.temporal_projection_dim !== 128) {
                setError("temporal_projection_dim must be 128")
                return
              }
            }
            void action("", {
              ...config,
              temporal_features: config.temporal_features && canEnableTemporal,
            })
          }}
        >
          <div className="space-y-3">
            <div className="text-[11px] font-semibold tracking-wide muted">
              MODEL
            </div>
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
              <Field label="Training stage">
                <select
                  className="control w-full"
                  value={config.stage}
                  onChange={(e) =>
                    setConfig({ ...config, stage: e.target.value })
                  }
                >
                  <option value="observation">Observation</option>
                  <option value="dynamics">Dynamics</option>
                </select>
              </Field>

              {config.stage === "observation" ? (
                <>
                  <Field label="Encoder">
                    <select
                      className="control w-full"
                      value={config.encoder}
                      onChange={(e) =>
                        setConfig({ ...config, encoder: e.target.value })
                      }
                    >
                      {registry.data?.encoders.map((v) => (
                        <option key={v}>{v}</option>
                      ))}
                    </select>
                  </Field>
                  <Field label="Decoder">
                    <select
                      className="control w-full"
                      value={config.decoder}
                      onChange={(e) =>
                        setConfig({ ...config, decoder: e.target.value })
                      }
                    >
                      {registry.data?.decoders.map((v) => (
                        <option key={v}>{v}</option>
                      ))}
                    </select>
                  </Field>
                  <Field label="Mask ratio">
                    <input
                      required
                      type="number"
                      min={0.001}
                      max={0.999}
                      step="any"
                      className="control w-full"
                      value={config.mask_ratio}
                      onChange={(e) =>
                        setConfig({
                          ...config,
                          mask_ratio: Number(e.target.value),
                        })
                      }
                    />
                  </Field>
                </>
              ) : (
                <Field label="Algorithm">
                  <select
                    className="control w-full"
                    value={config.algorithm}
                    onChange={(e) =>
                      setConfig({ ...config, algorithm: e.target.value })
                    }
                  >
                    {registry.data?.algorithms.map((v) => (
                      <option key={v}>{v}</option>
                    ))}
                  </select>
                </Field>
              )}

              {gated ? (
                <Field label="Time gate">
                  <select
                    className="control w-full"
                    value={config.gate}
                    onChange={(e) =>
                      setConfig({ ...config, gate: e.target.value })
                    }
                  >
                    {registry.data?.gates.map((v) => (
                      <option key={v}>{v}</option>
                    ))}
                  </select>
                </Field>
              ) : null}

              <Field label="Device">
                <select
                  className="control w-full"
                  value={config.device}
                  onChange={(e) =>
                    setConfig({ ...config, device: e.target.value })
                  }
                >
                  {["auto", "cpu", "mps", "cuda"].map((v) => (
                    <option key={v}>{v}</option>
                  ))}
                </select>
              </Field>
            </div>
          </div>

          {config.stage === "observation" ? (
            <div className="space-y-3">
              <div className="text-[11px] font-semibold tracking-wide muted">
                TEMPORAL FEATURE ENHANCEMENT
              </div>
              <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
                <Field
                  label="Enable temporal enhancement"
                  hint={
                    canEnableTemporal
                      ? "Gated fusion after clinical projection"
                      : "Requires transformer encoder"
                  }
                >
                  <label className="flex items-center gap-2 text-sm">
                    <input
                      type="checkbox"
                      checked={config.temporal_features && canEnableTemporal}
                      disabled={!canEnableTemporal}
                      onChange={(e) =>
                        setConfig({
                          ...config,
                          temporal_features: e.target.checked,
                        })
                      }
                    />
                    Enabled
                  </label>
                </Field>
                <Field label="Rolling window (visits)">
                  <input
                    type="number"
                    min={2}
                    max={32}
                    className="control w-full"
                    disabled={!config.temporal_features || !canEnableTemporal}
                    value={config.temporal_window}
                    onChange={(e) =>
                      setConfig({
                        ...config,
                        temporal_window: Number(e.target.value),
                      })
                    }
                  />
                </Field>
                <Field label="Normalization">
                  <select
                    className="control w-full"
                    disabled={!config.temporal_features || !canEnableTemporal}
                    value={config.temporal_normalization}
                    onChange={(e) =>
                      setConfig({
                        ...config,
                        temporal_normalization: e.target.value,
                      })
                    }
                  >
                    <option value="train_zscore">Train Z-Score</option>
                  </select>
                </Field>
                <Field label="Fusion">
                  <select
                    className="control w-full"
                    disabled={!config.temporal_features || !canEnableTemporal}
                    value={config.temporal_fusion}
                    onChange={(e) =>
                      setConfig({
                        ...config,
                        temporal_fusion: e.target.value,
                      })
                    }
                  >
                    <option value="gated">Gated Fusion</option>
                  </select>
                </Field>
                <Field label="Enabled feature count">
                  <div className="control flex items-center text-sm tabular-nums">
                    {config.temporal_features && canEnableTemporal
                      ? temporalEnabledCount
                      : 0}{" "}
                    / 53
                  </div>
                </Field>
              </div>
              <div className="flex flex-wrap gap-3 text-sm">
                {(
                  [
                    ["elapsed_time", "Elapsed time (1)"],
                    ["state_change", "State change (20)"],
                    ["historical_trend", "Historical trend (20)"],
                    ["observation_age", "Observation age (10)"],
                    ["treatment_history", "Treatment history (2)"],
                  ] as const
                ).map(([key, label]) => (
                  <label key={key} className="flex items-center gap-2">
                    <input
                      type="checkbox"
                      disabled={!config.temporal_features || !canEnableTemporal}
                      checked={config.temporal_groups[key]}
                      onChange={(e) =>
                        setConfig({
                          ...config,
                          temporal_groups: {
                            ...config.temporal_groups,
                            [key]: e.target.checked,
                          },
                        })
                      }
                    />
                    {label}
                  </label>
                ))}
              </div>
            </div>
          ) : null}

          <div className="space-y-3">
            <div className="text-[11px] font-semibold tracking-wide muted">
              DATA
            </div>
            <div className="grid gap-3 sm:grid-cols-2">
              <Field label="Dataset" hint="Directory name under artifacts/">
                <input
                  required
                  className="control w-full"
                  value={config.data}
                  onChange={(e) =>
                    setConfig({ ...config, data: e.target.value })
                  }
                />
              </Field>
              {dynamics ? (
                <Field
                  label="Observation checkpoint"
                  hint="Frozen MWM-O run id"
                >
                  <select required className="control w-full" value={config.observation}
                    onChange={(e) => setConfig({ ...config, observation: e.target.value })}>
                    <option value="">Select observation checkpoint</option>
                    {observations.data?.runs.map((run) => (
                      <option key={run.id} value={run.id}>{run.id} · {run.config.treatment_alignment === "previous_visit" ? "aligned" : "legacy"}</option>
                    ))}
                  </select>
                </Field>
              ) : null}
            </div>
          </div>

          <div className="space-y-3">
            <div className="flex items-center justify-between gap-3">
              <div className="text-[11px] font-semibold tracking-wide muted">
                TRAINING
              </div>
              <button
                type="button"
                className="text-[11px] muted underline-offset-2 hover:underline"
                onClick={() => setAdvanced((v) => !v)}
              >
                {advanced ? "Hide advanced" : "Show advanced"}
              </button>
            </div>
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
              {(
                [
                  ["epochs", "Epochs"],
                  ["batch_size", "Batch size"],
                  ["lr", "Learning rate"],
                  ["patience", "Patience"],
                ] as const
              ).map(([key, label]) => (
                <Field key={key} label={label}>
                  <input
                    required
                    type="number"
                    min={key === "lr" ? 0.00000001 : 1}
                    step={key === "lr" ? "any" : 1}
                    className="control w-full"
                    value={config[key]}
                    onChange={(e) =>
                      setConfig({
                        ...config,
                        [key]: Number(e.target.value),
                      })
                    }
                  />
                </Field>
              ))}
            </div>

            {advanced ? (
              <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3 rounded-md border border-border/70 bg-muted/40 p-3">
                {dynamics ? (
                  <Field label="Rollout steps">
                    <input
                      required
                      type="number"
                      min={1}
                      className="control w-full"
                      value={config.rollout_steps}
                      onChange={(e) =>
                        setConfig({
                          ...config,
                          rollout_steps: Number(e.target.value),
                        })
                      }
                    />
                  </Field>
                ) : null}
                {gated ? (
                  <Field label="τ (days)">
                    <input
                      required
                      type="number"
                      min={1}
                      step="any"
                      className="control w-full"
                      value={config.tau_days}
                      onChange={(e) =>
                        setConfig({
                          ...config,
                          tau_days: Number(e.target.value),
                        })
                      }
                    />
                  </Field>
                ) : null}
                {ode ? (
                  <Field label="RK4 max step (days)">
                    <input
                      required
                      type="number"
                      min={0.01}
                      max={3650}
                      step="any"
                      className="control w-full"
                      value={config.step_days}
                      onChange={(e) =>
                        setConfig({
                          ...config,
                          step_days: Number(e.target.value),
                        })
                      }
                    />
                  </Field>
                ) : null}
                {dynamics ? (
                  <>
                    <Field
                      label="Time consistency λ"
                      hint="0 = off · try 0.01 / 0.1 / 1"
                    >
                      <input
                        required
                        type="number"
                        min={0}
                        step="any"
                        className="control w-full"
                        value={config.time_weight}
                        onChange={(e) =>
                          setConfig({
                            ...config,
                            time_weight: Number(e.target.value),
                          })
                        }
                      />
                    </Field>
                    <Field label="Clinical prediction λ" hint="0 = off">
                      <input
                        required
                        type="number"
                        min={0}
                        step="any"
                        className="control w-full"
                        value={config.clinical_weight}
                        onChange={(e) =>
                          setConfig({
                            ...config,
                            clinical_weight: Number(e.target.value),
                          })
                        }
                      />
                    </Field>
                  </>
                ) : null}
              </div>
            ) : null}
          </div>

          <div className="flex flex-wrap items-center gap-3 pt-1">
            <button
              disabled={busy || !registry.data || (dynamics && !observations.data?.runs.some(r => r.id === config.observation))}
              className="rounded-md bg-foreground px-4 py-2 text-sm font-medium text-background disabled:opacity-50"
              type="submit"
            >
              Create experiment
            </button>
            <span className="text-xs muted">
              Then press Start on the new row
            </span>
          </div>
        </form>

        {(error || registry.error || jobs.error || log.error) && (
          <p role="alert" className="text-sm text-red-500 break-all">
            {error || String(registry.error || jobs.error || log.error)}
          </p>
        )}
      </section>

      <section className="panel flex min-w-0 flex-col overflow-hidden">
        <div className="border-b border-border px-5 py-4">
          <h2 className="font-semibold">Queue</h2>
          <p className="mt-1 text-xs muted">
            {jobs.data?.jobs.length ?? 0} jobs · select a row for live log
          </p>
        </div>

        <div className="max-h-[22rem] overflow-auto">
          {!jobs.data?.jobs.length ? (
            <p className="p-5 text-sm muted">No jobs yet.</p>
          ) : (
            <table className="w-full text-xs text-left">
              <thead className="sticky top-0 bg-card">
                <tr className="text-muted-foreground">
                  <th className="px-4 py-2 font-medium">Job</th>
                  <th className="px-2 py-2 font-medium">Status</th>
                  <th className="px-2 py-2 font-medium">Progress</th>
                  <th className="px-2 py-2 font-medium">Model</th>
                  <th className="px-4 py-2 font-medium text-right">Action</th>
                </tr>
              </thead>
              <tbody>
                {jobs.data.jobs.map((j) => {
                  const model =
                    j.config.stage === "observation"
                      ? `${j.config.encoder} / ${j.config.decoder}`
                      : String(j.config.algorithm)
                  return (
                    <tr
                      key={j.id}
                      className={
                        "border-t border-border cursor-pointer transition-colors " +
                        (selected === j.id
                          ? "bg-muted/70"
                          : "hover:bg-muted/40")
                      }
                      onClick={() => setSelected(j.id)}
                    >
                      <td className="px-4 py-2.5">
                        <div className="font-medium tabular-nums">
                          {shortId(j.id)}
                        </div>
                        <div className="mt-0.5 max-w-[18rem] truncate muted">
                          {j.id}
                        </div>
                      </td>
                      <td className="px-2 py-2.5">
                        <span
                          className={
                            "inline-flex rounded-full px-2 py-0.5 text-[11px] font-medium " +
                            (statusClass[j.status] ?? statusClass.unknown)
                          }
                        >
                          {j.status}
                        </span>
                      </td>
                      <td className="min-w-28 px-2 py-2.5">
                        <div className="flex items-center gap-2">
                          <progress
                            className="h-1.5 w-20 overflow-hidden rounded-full accent-red-600"
                            value={j.epoch ?? 0}
                            max={j.max_epochs ?? 1}
                          />
                          <span className="tabular-nums muted">
                            {j.epoch ?? 0}/{j.max_epochs ?? "—"}
                          </span>
                        </div>
                      </td>
                      <td className="px-2 py-2.5">
                        <div>{model}</div>
                        {j.config.stage !== "observation" ? (
                          <div className="mt-0.5 muted">
                            λt {String(j.config.time_weight ?? 0)} · λc{" "}
                            {String(j.config.clinical_weight ?? 0)}
                          </div>
                        ) : null}
                      </td>
                      <td className="px-4 py-2.5 text-right">
                        <div className="inline-flex items-center justify-end gap-1.5">
                          {j.status === "created" ? (
                            <button
                              disabled={busy}
                              className="rounded border border-border px-2.5 py-1 hover:bg-muted"
                              onClick={(e) => {
                                e.stopPropagation()
                                void action("/" + j.id + "/start", {})
                              }}
                            >
                              Start
                            </button>
                          ) : null}
                          {j.status === "running" ? (
                            <button
                              disabled={busy}
                              className="rounded border border-border px-2.5 py-1 hover:bg-muted"
                              onClick={(e) => {
                                e.stopPropagation()
                                void action("/" + j.id + "/stop", {})
                              }}
                            >
                              Stop
                            </button>
                          ) : null}
                          {j.status !== "running" && j.status !== "stopping" ? (
                            <button
                              disabled={busy}
                              className="rounded border border-red-500/40 px-2.5 py-1 text-red-600 hover:bg-red-500/10 dark:text-red-400"
                              onClick={(e) => {
                                e.stopPropagation()
                                void remove(j.id)
                              }}
                            >
                              Delete
                            </button>
                          ) : null}
                        </div>
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          )}
        </div>
      </section>

      <section className="panel p-5 space-y-3">
        <h2 className="font-semibold">Training metrics</h2>
        {metrics.error ? <p role="alert" className="text-sm text-red-500">{String(metrics.error)}</p> : null}
        {metrics.data?.history.length ? (
          <ResponsiveContainer width="100%" height={240}>
            <LineChart data={metrics.data.history}>
              <XAxis dataKey="epoch" /><YAxis /><Tooltip /><Legend />
              <Line dataKey="train_loss" name="Train objective" stroke="var(--training-train)" dot={false} />
              <Line dataKey="val_loss" name="Validation objective" stroke="var(--training-val)" strokeDasharray="5 4" dot={false} />
              <Line dataKey="train_clinical_loss" name="Clinical loss" stroke="var(--training-clinical)" dot={false} />
            </LineChart>
          </ResponsiveContainer>
        ) : <p className="text-xs muted">Waiting for recorded epochs.</p>}
        {metrics.data?.job.status === "completed" && metrics.data.report ? (
          <>
            {metrics.data.job.config.stage === "observation" ? (
              <button className="control" onClick={() => setConfig(c => ({ ...c, stage: "dynamics", observation: selected, data: String(metrics.data?.job.config.data ?? c.data) }))}>Use checkpoint for dynamics</button>
            ) : <button className="control" onClick={() => onInspect?.(selected)}>Inspect completed run</button>}
            <details><summary className="text-sm cursor-pointer">Evaluation report</summary>
              <pre className="max-h-80 overflow-auto text-xs">{JSON.stringify(metrics.data.report, null, 2)}</pre>
            </details>
          </>
        ) : null}
      </section>
      <section className="panel flex min-h-[16rem] flex-col overflow-hidden">
        <div className="flex items-center justify-between gap-3 border-b border-border px-5 py-3">
          <h2 className="text-sm font-semibold">
            Live log
            {selected ? (
              <span className="ml-2 font-normal muted">
                · {shortId(selected)}
              </span>
            ) : null}
          </h2>
        </div>
        <pre
          ref={logRef}
          className="max-h-[28rem] min-h-[14rem] flex-1 overflow-auto whitespace-pre-wrap p-4 text-[11px] leading-relaxed"
        >
          {selected
            ? log.data?.log || "Waiting for output…"
            : "Select a job in Queue to view its log."}
        </pre>
      </section>
    </div>
  )
}
