import { useMemo, useState, type ReactNode } from "react"
import { useQuery, useQueryClient } from "@tanstack/react-query"
import { ArrowDown, ArrowUp, ArrowUpDown } from "lucide-react"
import { cn } from "cn"
import { Button } from "../components/ui/button"
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "../components/ui/table"

type Stage = "observation" | "dynamics"
type Job = {
  id: string
  status: string
  report_id?: string
  started_at?: string
  finished_at?: string
  elapsed_seconds?: number
  error?: string
  config: { stage: Stage; run: string; data: string; split: string; device: string }
}

const base = "/api/v1/algorithm-jobs"

async function request<T>(path: string, body?: unknown): Promise<T> {
  const res = await fetch(
    base + path,
    body === undefined
      ? { cache: "no-store" }
      : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) },
  )
  if (!res.ok) throw new Error(await res.text())
  return res.json()
}

const stamp = (v?: string) => (v ? new Date(v).toLocaleString() : "—")

const statusClass: Record<string, string> = {
  created: "bg-muted text-muted-foreground",
  queued: "bg-muted text-muted-foreground",
  running: "bg-amber-500/15 text-amber-700 dark:text-amber-400",
  stopping: "bg-amber-500/15 text-amber-700 dark:text-amber-400",
  completed: "bg-emerald-500/15 text-emerald-700 dark:text-emerald-400",
  failed: "bg-red-500/15 text-red-600 dark:text-red-400",
  unknown: "bg-muted text-muted-foreground",
}

type CheckpointMeta = {
  id: string
  title: string
  subtitle: string
  variant: "baseline" | "partial" | "full" | "other"
  stageLabel: string
}

function checkpointMeta(id: string, stage: Stage): CheckpointMeta {
  const lower = id.toLowerCase()
  const variant: CheckpointMeta["variant"] = lower.includes("baseline")
    ? "baseline"
    : lower.includes("partial")
      ? "partial"
      : lower.includes("full")
        ? "full"
        : "other"

  const variantLabel =
    variant === "baseline" ? "Baseline" : variant === "partial" ? "Partial" : variant === "full" ? "Full" : ""

  // Drop trailing hash / uuid-like chunks for a readable slug.
  const parts = id.split("-").filter(Boolean)
  const kept: string[] = []
  for (const part of parts) {
    if (/^[0-9a-f]{8,}$/i.test(part)) break
    kept.push(part)
  }
  const slug = kept
    .filter((p, i) => !(i < 2 && /^(mwm|o|d)$/i.test(p)))
    .join("-")

  const title = variantLabel || slug || id.slice(0, 24)
  const subtitle = slug && variantLabel && slug !== variantLabel.toLowerCase() ? slug : id.length > 42 ? `${id.slice(0, 34)}…` : id

  return {
    id,
    title,
    subtitle,
    variant,
    stageLabel: stage === "dynamics" ? "Dynamics" : "Observation",
  }
}

const variantTone: Record<CheckpointMeta["variant"], string> = {
  baseline: "border-slate-400/40 bg-slate-500/10 text-slate-700 dark:text-slate-300",
  partial: "border-teal-500/30 bg-teal-500/10 text-teal-700 dark:text-teal-300",
  full: "border-violet-500/30 bg-violet-500/10 text-violet-700 dark:text-violet-300",
  other: "border-border bg-muted text-muted-foreground",
}

function Field({ label, hint, children }: { label: string; hint?: string; children: ReactNode }) {
  return (
    <label className="grid gap-1.5 text-xs">
      <span className="font-medium text-foreground/80">{label}</span>
      {children}
      {hint ? <span className="muted leading-snug">{hint}</span> : null}
    </label>
  )
}

function StatusPill({ status }: { status: string }) {
  return (
    <span className={`inline-flex rounded-full px-2 py-0.5 text-[11px] font-medium capitalize ${statusClass[status] ?? statusClass.unknown}`}>
      {status}
    </span>
  )
}

type JobSortKey = "model" | "dataset" | "split" | "status" | "started" | "elapsed"

function SortableHead({
  label,
  column,
  sortKey,
  sortDir,
  onSort,
  className,
}: {
  label: string
  column: JobSortKey
  sortKey: JobSortKey
  sortDir: "asc" | "desc"
  onSort: (key: JobSortKey) => void
  className?: string
}) {
  const active = sortKey === column
  const Icon = !active ? ArrowUpDown : sortDir === "asc" ? ArrowUp : ArrowDown
  return (
    <TableHead className={className}>
      <Button
        type="button"
        variant="ghost"
        size="sm"
        className={cn("-ml-2 h-8 px-2 text-xs font-medium", active ? "text-foreground" : "text-muted-foreground")}
        onClick={() => onSort(column)}
      >
        {label}
        <Icon data-icon="inline-end" className="opacity-70" />
      </Button>
    </TableHead>
  )
}

export default function BenchmarkJobs({ onReport }: { onReport: (stage: Stage, id: string) => void }) {
  const client = useQueryClient()
  const sources = useQuery({
    queryKey: ["benchmark-sources"],
    queryFn: () => request<{ runs: { id: string; stage: Stage }[]; datasets: string[] }>("/benchmark/sources"),
    refetchInterval: 10000,
  })
  const jobs = useQuery({
    queryKey: ["benchmark-jobs"],
    queryFn: () => request<{ jobs: Job[] }>("/benchmark/jobs"),
    refetchInterval: 2000,
  })

  const [stage, setStage] = useState<Stage>("dynamics")
  const [chosen, setChosen] = useState<string[] | null>(null)
  const [data, setData] = useState("")
  const [device, setDevice] = useState("auto")
  const [split, setSplit] = useState("val")
  const [selected, setSelected] = useState("")
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState("")
  const [search, setSearch] = useState("")
  const [jobFilter, setJobFilter] = useState<"all" | "active" | "completed" | "failed">("all")
  const [sortKey, setSortKey] = useState<JobSortKey>("started")
  const [sortDir, setSortDir] = useState<"asc" | "desc">("desc")

  const available = (sources.data?.runs ?? []).filter((r) => r.stage === stage)
  const metas = useMemo(
    () => available.map((r) => checkpointMeta(r.id, stage)).sort((a, b) => a.title.localeCompare(b.title) || a.id.localeCompare(b.id)),
    [available, stage],
  )
  const filtered = metas.filter((m) => {
    const q = search.trim().toLowerCase()
    if (!q) return true
    return [m.id, m.title, m.subtitle, m.variant].join(" ").toLowerCase().includes(q)
  })

  const activeRuns = (chosen ?? available.slice(0, 1).map((r) => r.id)).filter((id) => available.some((r) => r.id === id))
  const active = jobs.data?.jobs.some((j) => ["queued", "running", "stopping", "unknown"].includes(j.status))
  const datasets = sources.data?.datasets ?? []
  const activeData = datasets.includes(data) ? data : (datasets[0] ?? "")

  const temporalIds = metas.filter((m) => m.variant !== "other").map((m) => m.id)
  const canPickTrio = temporalIds.length >= 2

  const visibleJobs = (jobs.data?.jobs ?? []).filter((j) => {
    if (jobFilter === "all") return true
    if (jobFilter === "active") return ["created", "queued", "running", "stopping", "unknown"].includes(j.status)
    if (jobFilter === "completed") return j.status === "completed"
    return j.status === "failed"
  })

  const sortedJobs = useMemo(() => {
    const rows = [...visibleJobs]
    const dir = sortDir === "asc" ? 1 : -1
    rows.sort((a, b) => {
      const ma = checkpointMeta(a.config.run, a.config.stage)
      const mb = checkpointMeta(b.config.run, b.config.stage)
      let cmp = 0
      switch (sortKey) {
        case "model":
          cmp = ma.title.localeCompare(mb.title) || a.config.run.localeCompare(b.config.run)
          break
        case "dataset":
          cmp = a.config.data.localeCompare(b.config.data)
          break
        case "split":
          cmp = a.config.split.localeCompare(b.config.split)
          break
        case "status":
          cmp = a.status.localeCompare(b.status)
          break
        case "started":
          cmp = (a.started_at ?? "").localeCompare(b.started_at ?? "")
          break
        case "elapsed":
          cmp = (a.elapsed_seconds ?? -1) - (b.elapsed_seconds ?? -1)
          break
      }
      return cmp * dir
    })
    return rows
  }, [visibleJobs, sortKey, sortDir])

  function toggleSort(column: JobSortKey) {
    if (sortKey === column) {
      setSortDir((d) => (d === "asc" ? "desc" : "asc"))
      return
    }
    setSortKey(column)
    setSortDir(column === "started" || column === "elapsed" ? "desc" : "asc")
  }

  const log = useQuery({
    queryKey: ["benchmark-log", selected],
    queryFn: () => request<{ job: Job; log: string }>("/" + selected + "/log"),
    enabled: !!selected,
    refetchInterval: 2000,
  })

  async function action(fn: () => Promise<void>) {
    setBusy(true)
    setError("")
    try {
      await fn()
    } catch (e) {
      setError(String(e))
    } finally {
      setBusy(false)
      await client.invalidateQueries({ queryKey: ["benchmark-jobs"] })
      await client.invalidateQueries({ queryKey: ["dynamics-benchmark"] })
      await client.invalidateQueries({ queryKey: ["observation-benchmark"] })
    }
  }

  function toggleRun(id: string, checked: boolean) {
    if (checked) {
      if (activeRuns.length >= 20) return
      setChosen([...activeRuns, id])
      return
    }
    setChosen(activeRuns.filter((x) => x !== id))
  }

  const selectedMetas = activeRuns.map((id) => checkpointMeta(id, stage))

  return (
    <div className="space-y-4">
      <section className="panel p-4 space-y-3">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h2 className="font-semibold">Run Benchmark</h2>
            <p className="text-xs muted mt-1 max-w-2xl">
              Evaluate finished checkpoints without retraining. For temporal experiments, pick Dynamics → Baseline / Partial / Full, then open the Dynamics tab to compare clinical metrics.
            </p>
          </div>
          <ol className="flex flex-wrap gap-2 text-[11px] muted">
            {[
              "1 · Stage & data",
              "2 · Select models",
              "3 · Run",
              "4 · View report",
            ].map((step) => (
              <li key={step} className="rounded-full border border-border px-2.5 py-1">
                {step}
              </li>
            ))}
          </ol>
        </div>

        <div className="grid grid-cols-1 xl:grid-cols-[minmax(240px,320px)_minmax(0,1fr)] gap-4">
          <div className="space-y-3 rounded-lg border border-border bg-muted/30 p-3">
            <p className="text-xs font-medium text-foreground/80">Configuration</p>
            <Field label="Model stage" hint="Dynamics = multi-step clinical forecast. Observation = reconstruction only.">
              <div className="grid grid-cols-2 gap-1 rounded-md border border-border bg-background p-1">
                {([
                  ["dynamics", "Dynamics"],
                  ["observation", "Observation"],
                ] as const).map(([value, label]) => (
                  <button
                    key={value}
                    type="button"
                    className={`rounded px-2 py-1.5 text-xs font-medium transition-colors ${
                      stage === value ? "bg-foreground text-background" : "text-muted-foreground hover:bg-muted"
                    }`}
                    onClick={() => {
                      setStage(value)
                      setChosen(null)
                      setSearch("")
                    }}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </Field>
            <Field label="Dataset">
              <select className="control w-full" value={activeData} onChange={(e) => setData(e.target.value)}>
                {datasets.map((d) => (
                  <option key={d}>{d}</option>
                ))}
              </select>
            </Field>
            <Field label="Split" hint="Validation is the default for development comparison.">
              <select className="control w-full" value={split} onChange={(e) => setSplit(e.target.value)}>
                <option value="val">Validation</option>
                <option value="test">Test (research only)</option>
              </select>
            </Field>
            <Field label="Device">
              <select className="control w-full" value={device} onChange={(e) => setDevice(e.target.value)}>
                {["auto", "cpu", "mps", "cuda"].map((d) => (
                  <option key={d}>{d}</option>
                ))}
              </select>
            </Field>

            <div className="pt-1 space-y-2 border-t border-border">
              <button
                className="control w-full font-semibold bg-foreground text-background border-foreground disabled:opacity-40"
                disabled={busy || active || !activeRuns.length || !activeData}
                onClick={() =>
                  void action(async () => {
                    const result = await request<{ jobs: Job[] }>("/benchmark/batch", {
                      stage,
                      runs: activeRuns,
                      data: activeData,
                      split,
                      device,
                    })
                    setSelected(result.jobs[0]?.id ?? "")
                    setJobFilter("active")
                  })
                }
              >
                {busy || active ? "Benchmark running…" : `Run Benchmark (${activeRuns.length})`}
              </button>
              {activeRuns.length > 0 && (
                <p className="text-[11px] muted leading-snug">
                  Will evaluate: {selectedMetas.map((m) => m.title).join(" · ")}
                </p>
              )}
              {error && (
                <p role="alert" className="text-xs text-red-500 break-words">
                  {error}
                </p>
              )}
              {sources.error && (
                <p role="alert" className="text-xs text-red-500">
                  {String(sources.error)}
                </p>
              )}
            </div>
          </div>

          <div className="space-y-3 rounded-lg border border-border p-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <p className="text-xs font-medium text-foreground/80">Checkpoints</p>
                <p className="text-[11px] muted">
                  {activeRuns.length} selected · {available.length} available · max 20
                </p>
              </div>
              <div className="flex flex-wrap gap-2">
                {canPickTrio && (
                  <button
                    type="button"
                    className="control text-xs"
                    title="Select Baseline / Partial / Full for this stage"
                    onClick={() => setChosen(temporalIds.slice(0, 20))}
                  >
                    Select temporal trio
                  </button>
                )}
                <button type="button" className="control text-xs" onClick={() => setChosen(available.slice(0, 20).map((r) => r.id))}>
                  Select all
                </button>
                <button type="button" className="control text-xs" onClick={() => setChosen([])}>
                  Clear
                </button>
              </div>
            </div>

            <input
              className="control w-full"
              aria-label="Search checkpoints"
              placeholder="Search baseline, partial, full, or run id…"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />

            {sources.isPending && <p className="text-sm muted">Loading checkpoints…</p>}
            {!sources.isPending && !available.length && (
              <div className="rounded-md border border-dashed border-border bg-muted/20 px-4 py-8 text-center text-sm muted">
                No {stage} checkpoints found. Finish training first, then refresh this page.
              </div>
            )}

            <div className="max-h-[360px] overflow-auto rounded-md border border-border divide-y divide-border">
              {filtered.map((m) => {
                const checked = activeRuns.includes(m.id)
                const disabled = !checked && activeRuns.length >= 20
                return (
                  <label
                    key={m.id}
                    className={`flex cursor-pointer items-start gap-3 px-3 py-2.5 text-sm transition-colors hover:bg-muted/50 ${
                      checked ? "bg-muted/60" : ""
                    } ${disabled ? "opacity-50" : ""}`}
                  >
                    <input
                      type="checkbox"
                      className="mt-1"
                      checked={checked}
                      disabled={disabled}
                      onChange={(e) => toggleRun(m.id, e.target.checked)}
                    />
                    <span className="min-w-0 flex-1">
                      <span className="flex flex-wrap items-center gap-2">
                        <span className="font-medium text-foreground">{m.title}</span>
                        <span className={`rounded-full border px-2 py-0.5 text-[10px] font-medium ${variantTone[m.variant]}`}>
                          {m.variant === "other" ? m.stageLabel : m.variant}
                        </span>
                      </span>
                      <span className="mt-0.5 block truncate text-[11px] muted font-mono" title={m.id}>
                        {m.subtitle}
                      </span>
                    </span>
                  </label>
                )
              })}
              {!sources.isPending && available.length > 0 && filtered.length === 0 && (
                <p className="px-3 py-6 text-center text-sm muted">No checkpoints match “{search}”.</p>
              )}
            </div>

            {selectedMetas.length > 0 && (
              <div className="flex flex-wrap gap-2">
                {selectedMetas.map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    className="control text-[11px]"
                    title={m.id}
                    onClick={() => toggleRun(m.id, false)}
                  >
                    {m.title} ×
                  </button>
                ))}
              </div>
            )}
          </div>
        </div>
      </section>

      <section className="panel p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="font-semibold">Evaluation jobs</h3>
            <p className="text-xs muted mt-0.5">Completed jobs open in Observation or Dynamics for chart comparison.</p>
          </div>
          <div className="flex flex-wrap gap-1 rounded-md border border-border p-1">
            {(
              [
                ["all", "All"],
                ["active", "Active"],
                ["completed", "Done"],
                ["failed", "Failed"],
              ] as const
            ).map(([value, label]) => (
              <button
                key={value}
                type="button"
                className={`rounded px-2.5 py-1 text-xs ${
                  jobFilter === value ? "bg-muted font-semibold" : "text-muted-foreground hover:bg-muted/50"
                }`}
                onClick={() => setJobFilter(value)}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        {jobs.error && (
          <p role="alert" className="text-sm text-red-500">
            {String(jobs.error)}
          </p>
        )}
        {!jobs.isPending && !visibleJobs.length && (
          <div className="rounded-md border border-dashed border-border px-4 py-8 text-center text-sm muted">
            No evaluation jobs{jobFilter !== "all" ? ` in “${jobFilter}”` : " yet"}. Configure checkpoints above and run a benchmark.
          </div>
        )}

        {!!sortedJobs.length && (
          <div className="rounded-md border border-border">
            <Table className="text-xs">
              <TableHeader className="bg-muted/40">
                <TableRow className="hover:bg-transparent">
                  <SortableHead label="Model" column="model" sortKey={sortKey} sortDir={sortDir} onSort={toggleSort} />
                  <SortableHead label="Dataset" column="dataset" sortKey={sortKey} sortDir={sortDir} onSort={toggleSort} />
                  <SortableHead label="Split" column="split" sortKey={sortKey} sortDir={sortDir} onSort={toggleSort} />
                  <SortableHead label="Status" column="status" sortKey={sortKey} sortDir={sortDir} onSort={toggleSort} />
                  <SortableHead label="Started" column="started" sortKey={sortKey} sortDir={sortDir} onSort={toggleSort} />
                  <SortableHead label="Elapsed" column="elapsed" sortKey={sortKey} sortDir={sortDir} onSort={toggleSort} />
                  <TableHead className="text-xs text-muted-foreground">Actions</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {sortedJobs.map((j) => {
                  const meta = checkpointMeta(j.config.run, j.config.stage)
                  return (
                    <TableRow key={j.id} className="align-top">
                      <TableCell className="whitespace-normal">
                        <div className="font-medium">{meta.title}</div>
                        <div className="muted text-[11px]">
                          {j.config.stage} ·{" "}
                          <span className="font-mono" title={j.config.run}>
                            {meta.subtitle}
                          </span>
                        </div>
                        {j.error && (
                          <div role="alert" className="text-red-500 mt-1 max-w-md break-words">
                            {j.error}
                          </div>
                        )}
                      </TableCell>
                      <TableCell>{j.config.data}</TableCell>
                      <TableCell>{j.config.split === "val" ? "Validation" : j.config.split}</TableCell>
                      <TableCell>
                        <StatusPill status={j.status} />
                      </TableCell>
                      <TableCell className="text-muted-foreground">{stamp(j.started_at)}</TableCell>
                      <TableCell>{j.elapsed_seconds == null ? "—" : `${j.elapsed_seconds.toFixed(1)}s`}</TableCell>
                      <TableCell>
                        <div className="flex flex-wrap gap-1.5">
                          {j.status === "completed" && (
                            <Button
                              type="button"
                              variant="outline"
                              size="xs"
                              onClick={() => onReport(j.config.stage, j.report_id ?? j.id)}
                            >
                              View report
                            </Button>
                          )}
                          <Button type="button" variant="outline" size="xs" onClick={() => setSelected(j.id)}>
                            Log
                          </Button>
                          {j.status === "created" && (
                            <Button
                              type="button"
                              variant="outline"
                              size="xs"
                              disabled={busy}
                              onClick={() =>
                                void action(async () => {
                                  setSelected(j.id)
                                  await request("/" + j.id + "/start", {})
                                })
                              }
                            >
                              Start
                            </Button>
                          )}
                          {j.status === "running" && (
                            <Button
                              type="button"
                              variant="outline"
                              size="xs"
                              disabled={busy}
                              onClick={() =>
                                void action(async () => {
                                  await request("/" + j.id + "/stop", {})
                                })
                              }
                            >
                              Stop
                            </Button>
                          )}
                        </div>
                      </TableCell>
                    </TableRow>
                  )
                })}
              </TableBody>
            </Table>
          </div>
        )}
      </section>

      {selected && (
        <section className="panel p-4 space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="font-semibold">Evaluation log</h3>
              <p className="text-xs muted font-mono break-all">{selected}</p>
            </div>
            <div className="flex items-center gap-2">
              <StatusPill status={log.data?.job.status ?? "unknown"} />
              <button type="button" className="control text-xs" onClick={() => setSelected("")}>
                Close
              </button>
            </div>
          </div>
          {log.error && (
            <p role="alert" className="text-sm text-red-500">
              {String(log.error)}
            </p>
          )}
          <pre className="text-xs whitespace-pre-wrap break-all max-h-96 overflow-auto rounded-md border border-border bg-muted/30 p-3">
            {log.data?.log || (log.isPending ? "Loading log…" : "No log output yet.")}
          </pre>
          {log.data?.job.status === "completed" && (
            <p className="text-xs muted">
              Done. Use <button type="button" className="underline" onClick={() => onReport(log.data!.job.config.stage, log.data!.job.report_id ?? log.data!.job.id)}>View report</button> or open the {log.data.job.config.stage === "dynamics" ? "Dynamics" : "Observation"} tab.
            </p>
          )}
        </section>
      )}
    </div>
  )
}
