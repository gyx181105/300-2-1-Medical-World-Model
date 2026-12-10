import { useEffect, useRef, useState } from "react"
import { useQuery } from "@tanstack/react-query"
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts"

type Run = {
  id: string
  stage: string
  architecture: string
  out: string
  data: string
  epochs: number
  status: string
  started_at: number
  pid?: number
  error?: string
}

type Epoch = {
  epoch: number
  best?: boolean
  [key: string]: number | boolean | undefined
}

type Metrics = {
  history: Epoch[]
  report: Record<string, unknown> | null
  config?: Record<string, unknown> | null
}

type Series = { key: string; name: string; color: string; dash?: string; yAxisId?: "loss" | "score" }

const BASE = "/api/v1/algorithm-jobs/live/training"

/** Shared semantic chart tokens, responsive to light/dark mode. */
const CHART = {
  train: "var(--training-train)", val: "var(--training-val)",
  baseline: "var(--training-baseline)", lift: "var(--training-score)",
  latent: "var(--training-score)", single: "var(--training-train)",
  clinical: "var(--training-clinical)", gap: "var(--training-val)",
  grid: "var(--border)", tick: "var(--muted-foreground)", best: "var(--muted-foreground)",
} as const

const TOOLTIP_STYLE = {
  background: "var(--popover)", color: "var(--popover-foreground)",
  border: "1px solid var(--border)", borderRadius: 6, fontSize: 12,
}

const CONFIG_ORDER = [
  "model",
  "version",
  "encoder_config",
  "decoder_config",
  "dynamics_config",
  "algorithm",
  "hidden_dim",
  "latent_dim",
  "input_dim",
  "temporal_features",
  "temporal_parameters",
  "parameters",
  "epochs",
  "batch_size",
  "lr",
  "patience",
  "mask_ratio",
  "rollout_steps",
  "clinical_weight",
  "clinical_horizon",
  "clinical_decay",
  "clinical_loss_type",
  "huber_delta",
  "selection_metric",
  "time_weight",
  "seed",
  "device",
  "data",
  "observation",
  "observation_checkpoint",
  "treatment_alignment",
  "parameters",
  "feature_keys",
  "research_only",
  "training_dataset_sha256",
  "training_splits_sha256",
]

async function getJson<T>(url: string): Promise<T> {
  const response = await fetch(url, { cache: "no-store" })
  if (!response.ok) throw new Error(await response.text())
  return response.json()
}

function fmt(value: unknown, digits = 5): string {
  if (typeof value === "number" && Number.isFinite(value)) return value.toPrecision(digits)
  return "—"
}

function numeric(value: unknown): number | undefined {
  return typeof value === "number" && Number.isFinite(value) ? value : undefined
}

function pct(value: unknown, digits = 1): string {
  if (typeof value !== "number" || !Number.isFinite(value)) return "—"
  return `${(value * 100).toFixed(digits)}%`
}

function liftAgainstBaseline(pred?: number, baseline?: number): number | undefined {
  if (pred === undefined || baseline === undefined || baseline <= 0) return undefined
  return 1 - pred / baseline
}

function formatConfigValue(value: unknown): string {
  if (value == null) return "—"
  if (typeof value === "number" && Number.isFinite(value)) {
    return Number.isInteger(value) ? String(value) : value.toPrecision(5)
  }
  if (typeof value === "boolean") return value ? "true" : "false"
  if (Array.isArray(value)) return value.join(", ")
  if (typeof value === "object") {
    const record = value as Record<string, unknown>
    if ("type" in record) {
      const rest = Object.entries(record)
        .filter(([key]) => key !== "type")
        .map(([key, item]) => `${key}=${item}`)
      return rest.length ? `${String(record.type)} · ${rest.join(" · ")}` : String(record.type)
    }
    return JSON.stringify(value)
  }
  return String(value)
}

function orderedConfigEntries(config: Record<string, unknown> | null | undefined) {
  if (!config) return []
  const seen = new Set<string>()
  const ordered: Array<[string, unknown]> = []
  for (const key of CONFIG_ORDER) {
    if (key in config) {
      ordered.push([key, config[key]])
      seen.add(key)
    }
  }
  for (const key of Object.keys(config).sort()) {
    if (!seen.has(key)) ordered.push([key, config[key]])
  }
  return ordered
}

/** Derive experiment name from artifacts path (nested or legacy flat). */
function experimentNameFromOut(out: string): string {
  const parts = out.split("/").filter(Boolean)
  const experimentsIdx = parts.lastIndexOf("experiments")
  if (experimentsIdx >= 0 && parts[experimentsIdx + 1]) {
    return parts[experimentsIdx + 1]
  }
  const leaf = parts[parts.length - 1] ?? out
  const legacy = /^(?:mwm-[od]-)(.+)$/.exec(leaf)
  if (legacy?.[1]) return legacy[1]
  // Parent of stage folder when not under experiments/ (best-effort).
  if (
    (leaf === "observation" || leaf === "dynamics") &&
    parts.length >= 2
  ) {
    return parts[parts.length - 2]!
  }
  return leaf
}

function runLabel(run: Run): string {
  const experiment = experimentNameFromOut(run.out)
  return `${experiment} · ${run.stage} · ${run.status} · ${formatStarted(run.started_at)}`
}

function formatStarted(ts: number) {
  try {
    return new Date(ts * 1000).toLocaleString()
  } catch {
    return "—"
  }
}

/** Format elapsed training seconds as compact wall-clock text. */
function formatDuration(seconds: number | undefined): string {
  if (seconds === undefined || !Number.isFinite(seconds) || seconds < 0) return "—"
  const total = Math.round(seconds)
  const h = Math.floor(total / 3600)
  const m = Math.floor((total % 3600) / 60)
  const s = total % 60
  if (h > 0) return `${h}h ${m}m ${s}s`
  if (m > 0) return `${m}m ${s}s`
  return `${s}s`
}

function sumEpochSeconds(history: Epoch[]): number | undefined {
  let total = 0
  let found = false
  for (const point of history) {
    const epoch = numeric(point.epoch_seconds)
    if (epoch !== undefined) {
      total += epoch
      found = true
      continue
    }
    const train = numeric(point.train_seconds)
    const val = numeric(point.val_seconds)
    if (train !== undefined || val !== undefined) {
      total += (train ?? 0) + (val ?? 0)
      found = true
    }
  }
  return found ? total : undefined
}

function Stat({
  label,
  value,
  hint,
  tone = "default",
}: {
  label: string
  value: string
  hint?: string
  tone?: "default" | "brand" | "danger" | "ok"
}) {
  const toneClass =
    tone === "brand"
      ? "border-border bg-card"
      : tone === "danger"
        ? "border-border bg-card"
        : tone === "ok"
          ? "border-border bg-card"
          : "border-border/80 bg-muted/20"
  const accent =
    tone === "brand"
      ? "bg-foreground"
      : tone === "danger"
        ? "bg-[#e11d48]"
        : tone === "ok"
          ? "bg-foreground"
          : "bg-muted-foreground/30"
  const valueTone =
    tone === "brand"
      ? "text-foreground"
      : tone === "danger"
        ? "text-[#e11d48]"
        : tone === "ok"
          ? "text-foreground"
          : ""
  return (
    <div className={"relative overflow-hidden rounded-xl border p-3.5 " + toneClass}>
      <span className={"absolute inset-y-3 left-0 w-0.5 rounded-full " + accent} aria-hidden />
      <div className="pl-2.5">
        <div className="text-[11px] font-medium tracking-wide muted">{label}</div>
        <div className={"metric-value mt-1.5 text-[1.35rem] leading-none " + valueTone}>{value}</div>
        {hint ? <div className="mt-2 text-[11px] leading-snug muted">{hint}</div> : null}
      </div>
    </div>
  )
}

function MetaRow({ label, value, mono = true }: { label: string; value: string; mono?: boolean }) {
  return (
    <div className="flex flex-wrap justify-between gap-2 text-sm">
      <dt className="shrink-0 muted">{label}</dt>
      <dd
        className={"max-w-[72%] truncate text-right " + (mono ? "font-mono text-xs" : "")}
        title={value}
      >
        {value}
      </dd>
    </div>
  )
}

export default function LiveTraining() {
  const [selected, setSelected] = useState("")
  const [metaTab, setMetaTab] = useState<"config" | "log">("config")
  const [followLog, setFollowLog] = useState(true)
  const logRef = useRef<HTMLPreElement | null>(null)
  const runs = useQuery({
    queryKey: ["cli-live"],
    queryFn: () => getJson<{ runs: Run[] }>(BASE),
    refetchInterval: 2000,
  })
  const all = runs.data?.runs ?? []
  const active =
    all.find((run) => run.id === selected) ??
    all.find((run) => run.status === "running") ??
    all[0]
  const metrics = useQuery({
    queryKey: ["cli-live-metrics", active?.id],
    queryFn: () => getJson<Metrics>(`${BASE}/${active?.id}`),
    enabled: !!active,
    refetchInterval: 2000,
  })
  const log = useQuery({
    queryKey: ["cli-live-log", active?.id],
    queryFn: () =>
      getJson<{ log: string; source: string | null; empty: boolean }>(
        `${BASE}/${active?.id}/log`,
      ),
    enabled: !!active,
    refetchInterval: 2000,
  })

  useEffect(() => {
    if (metaTab !== "log" || !followLog) return
    const el = logRef.current
    if (!el) return
    el.scrollTop = el.scrollHeight
  }, [log.data?.log, followLog, metaTab])

  const history = metrics.data?.history ?? []
  const last = history[history.length - 1]
  const config = metrics.data?.config ?? null
  const configEntries = orderedConfigEntries(config)
  const cw = numeric(config?.clinical_weight)
  const tw = numeric(config?.time_weight)
  const patienceValue = numeric(config?.patience)
  const best = history.reduce<Epoch | undefined>((prev, point) => {
    const value = numeric(point.val_loss)
    if (value === undefined) return prev
    if (!prev || value < Number(prev.val_loss)) return point
    return prev
  }, undefined)
  const bestEpoch = numeric(metrics.data?.report?.best_epoch) ?? best?.epoch
  const stale = last && bestEpoch !== undefined ? last.epoch - bestEpoch : undefined
  const early =
    active?.status === "completed" &&
    last &&
    last.epoch < active.epochs &&
    patienceValue !== undefined &&
    stale !== undefined &&
    stale >= patienceValue
  const dynamics = active?.stage === "dynamics"
  const progressEpoch = last?.epoch ?? 0
  const progressMax = active?.epochs ?? numeric(config?.epochs) ?? 1
  const elapsedSeconds = sumEpochSeconds(history)
  const avgEpochSeconds =
    elapsedSeconds !== undefined && history.length > 0
      ? elapsedSeconds / history.length
      : undefined
  const statusLabel = early
    ? "Early stopped · best checkpoint restored"
    : active?.status === "completed"
      ? "Completed"
      : (active?.status ?? "—")

  const data: Array<
    Epoch & {
      gap?: number
      configured_lr?: number
      beat_baseline?: number
      beat_single_step?: number
    }
  > = history.map((point) => {
    const train = numeric(point.train_loss)
    const val = numeric(point.val_loss)
    const baseline = numeric(point.val_baseline_mse)
    const latent = numeric(point.val_latent_loss)
    const single = numeric(point.val_single_step_mse)
    const predForLift = dynamics ? latent ?? val : val
    return {
      ...point,
      gap: val !== undefined && train !== undefined ? val - train : undefined,
      configured_lr: numeric(config?.lr),
      beat_baseline: liftAgainstBaseline(predForLift, baseline),
      beat_single_step: liftAgainstBaseline(single, baseline),
    }
  })

  const lastLift = numeric(data[data.length - 1]?.beat_baseline)
  const bestLift = data.reduce<number | undefined>((prev, point) => {
    const value = numeric(point.beat_baseline)
    if (value === undefined) return prev
    if (prev === undefined || value > prev) return value
    return prev
  }, undefined)
  const hasLift = data.some((point) => typeof point.beat_baseline === "number")
  const hasLatent = data.some((point) => typeof point.val_latent_loss === "number")
  const hasClinical = data.some((point) => typeof point.val_clinical_loss === "number")
  const hasSingle = data.some((point) => typeof point.val_single_step_mse === "number")

  const terms = [
    {
      name: "SUP · State",
      value: numeric(last?.train_supervised_loss),
      weight: 1 as number | undefined,
      color: CHART.train,
    },
    {
      name: "CLI · Clinical",
      value: numeric(last?.train_clinical_loss),
      weight: cw,
      color: CHART.clinical,
    },
    {
      name: "TMP · Temporal",
      value: numeric(last?.train_time_loss),
      weight: tw,
      color: "var(--training-clinical)",
    },
  ]
  const contributions = terms.map((term) =>
    term.weight === 0
      ? 0
      : term.value !== undefined && term.weight !== undefined
        ? term.value * term.weight
        : undefined,
  )
  const total = contributions.every((value) => value !== undefined)
    ? contributions.reduce<number>((sum, value) => sum + (value ?? 0), 0)
    : undefined

  const plot = (
    title: string,
    description: string,
    series: Series[],
    options?: {
      height?: number
      empty?: string
      showScoreAxis?: boolean
      scoreFormatter?: (value: number) => string
      hero?: boolean
    },
  ) => {
    const available = series.filter((item) =>
      data.some((point) => typeof (point as Record<string, unknown>)[item.key] === "number"),
    )
    const height = options?.height ?? 240
    const hasLossAxis = available.some((item) => (item.yAxisId ?? "loss") === "loss")
    const hasScoreAxis =
      Boolean(options?.showScoreAxis) || available.some((item) => item.yAxisId === "score")
    const scoreFmt = options?.scoreFormatter ?? ((value: number) => pct(value, 0))
    const primaryAxis = hasLossAxis ? "loss" : "score"
    return (
      <div
        className={
          "relative min-w-0 overflow-hidden rounded-xl border p-4 " +
          (options?.hero
            ? "border-border/70 bg-muted/20"
            : "border-border/80 bg-muted/15")
        }
      >
        <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
          <div>
            <h3 className="text-sm font-semibold tracking-tight">{title}</h3>
            <p className="mt-0.5 text-xs muted">{description}</p>
          </div>
          {bestEpoch !== undefined ? (
            <span className="rounded-full border border-border bg-muted/40 px-2 py-0.5 font-mono text-[11px] muted">
              BEST · E{bestEpoch}
            </span>
          ) : null}
        </div>
        {available.length ? (
          <ResponsiveContainer width="100%" height={height}>
            <LineChart
              data={data}
              margin={{ top: 10, right: hasScoreAxis && hasLossAxis ? 14 : 8, left: 0, bottom: 0 }}
            >
              <CartesianGrid stroke={CHART.grid} strokeDasharray="3 6" vertical={false} />
              <XAxis
                dataKey="epoch"
                tick={{ fontSize: 10, fill: CHART.tick, fontFamily: "ui-monospace, monospace" }}
                axisLine={{ stroke: "rgba(148,163,184,0.25)" }}
                tickLine={false}
                dy={6}
              />
              {hasLossAxis ? (
                <YAxis
                  yAxisId="loss"
                  tick={{ fontSize: 10, fill: CHART.tick, fontFamily: "ui-monospace, monospace" }}
                  width={58}
                  axisLine={{ stroke: "rgba(148,163,184,0.25)" }}
                  tickLine={false}
                  tickFormatter={(value) => fmt(value, 4)}
                />
              ) : null}
              {hasScoreAxis ? (
                <YAxis
                  yAxisId="score"
                  orientation={hasLossAxis ? "right" : "left"}
                  domain={["auto", "auto"]}
                  tick={{ fontSize: 10, fill: CHART.lift, fontFamily: "ui-monospace, monospace" }}
                  width={hasLossAxis ? 48 : 52}
                  axisLine={{ stroke: "rgba(45,212,191,0.25)" }}
                  tickLine={false}
                  tickFormatter={(value) => scoreFmt(value)}
                />
              ) : null}
              <Tooltip
                contentStyle={TOOLTIP_STYLE}
                cursor={{ stroke: "rgba(148,163,184,0.35)", strokeWidth: 1 }}
                formatter={(value, name) =>
                  String(name).toLowerCase().includes("beat") ||
                  String(name).toLowerCase().includes("lift")
                    ? pct(value)
                    : fmt(value)
                }
                labelFormatter={(value) => `Epoch ${value}`}
              />
              <Legend
                verticalAlign="top"
                align="left"
                iconType="plainline"
                wrapperStyle={{
                  fontSize: 11,
                  paddingBottom: 10,
                  fontFamily: "ui-monospace, monospace",
                }}
              />
              {bestEpoch !== undefined && (
                <ReferenceLine
                  x={bestEpoch}
                  stroke={CHART.best}
                  strokeWidth={1.25}
                  strokeDasharray="4 4"
                  label={{
                    value: `BEST ${bestEpoch}`,
                    position: "insideTopRight",
                    fontSize: 10,
                    fill: CHART.best,
                    fontFamily: "ui-monospace, monospace",
                  }}
                />
              )}
              {available.map((item) => (
                <Line
                  key={item.key}
                  type="monotone"
                  yAxisId={item.yAxisId ?? primaryAxis}
                  dataKey={item.key}
                  name={item.name}
                  stroke={item.color}
                  strokeDasharray={item.dash}
                  strokeWidth={item.dash ? 1.5 : 2.2}
                  strokeOpacity={item.dash ? 0.85 : 1}
                  dot={false}
                  activeDot={{ r: 3.5, strokeWidth: 0, fill: item.color }}
                  isAnimationActive={false}
                  connectNulls
                />
              ))}
            </LineChart>
          </ResponsiveContainer>
        ) : (
          <div
            className="flex items-center justify-center rounded-lg border border-dashed border-border text-sm muted"
            style={{ height }}
          >
            {options?.empty ?? "No recorded metric"}
          </div>
        )}
      </div>
    )
  }

  return (
    <section className="panel space-y-4 p-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 className="font-semibold">Live Training · Results</h2>
          <p className="text-xs muted">
            Loss / baseline lift first · config folded below · refresh every 2s
          </p>
        </div>
        <select
          className="control"
          aria-label="Training run"
          value={selected}
          onChange={(event) => setSelected(event.target.value)}
        >
          <option value="">Auto-follow</option>
          {all.map((run) => (
            <option key={run.id} value={run.id}>
              {runLabel(run)}
            </option>
          ))}
        </select>
      </div>

      {runs.error || metrics.error ? (
        <p role="alert">{String(runs.error || metrics.error)}</p>
      ) : null}

      {!active ? (
        <p className="text-sm muted">
          Start train_observation.py or train_dynamics.py in your terminal. Use a new output
          directory under artifacts.
        </p>
      ) : (
        <>
          <div className="flex flex-wrap items-center gap-2.5">
            <strong className="tracking-tight" title={active.out}>
              {experimentNameFromOut(active.out)}
            </strong>
            <span className="rounded-full bg-foreground/10 px-2.5 py-0.5 text-[11px] font-medium text-foreground">
              {active.stage} · {active.architecture}
            </span>
            <span
              className={
                "inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-[11px] font-semibold capitalize " +
                (active.status === "running"
                  ? "border border-amber-500/40 bg-amber-500/20 text-amber-700 dark:text-amber-300"
                  : early
                    ? "border border-amber-500/30 bg-amber-500/10 text-amber-700 dark:text-amber-400"
                    : active.status === "completed"
                      ? "border border-emerald-500/30 bg-emerald-500/15 text-emerald-700 dark:text-emerald-400"
                      : active.status === "failed"
                        ? "border border-red-500/30 bg-red-500/15 text-red-600 dark:text-red-400"
                        : "bg-muted muted")
              }
            >
              {active.status === "running" ? (
                <span className="relative flex h-1.5 w-1.5" aria-hidden>
                  <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-amber-500 opacity-60" />
                  <span className="relative inline-flex h-1.5 w-1.5 rounded-full bg-amber-500" />
                </span>
              ) : null}
              {statusLabel}
            </span>
            <span className="text-xs muted">
              {formatConfigValue(config?.batch_size)} batch · lr {fmt(config?.lr)} ·{" "}
              {String(config?.device ?? "—")}
              {elapsedSeconds !== undefined ? ` · ${formatDuration(elapsedSeconds)}` : ""}
            </span>
          </div>

          <div className="grid grid-cols-2 gap-2.5 md:grid-cols-3 xl:grid-cols-6">
            <Stat
              label="Epoch"
              value={`${progressEpoch}/${progressMax}`}
              hint={
                patienceValue !== undefined
                  ? `patience ${stale ?? "—"}/${patienceValue}`
                  : undefined
              }
            />
            <Stat label="Train loss" value={fmt(last?.train_loss)} tone="brand" />
            <Stat
              label="Val loss"
              value={fmt(last?.val_loss)}
              hint={bestEpoch !== undefined ? `best ${fmt(best?.val_loss)} @ ${bestEpoch}` : undefined}
              tone="danger"
            />
            <Stat
              label={dynamics ? "Latent vs baseline" : "Val vs baseline"}
              value={pct(lastLift)}
              hint={
                bestLift !== undefined
                  ? `best lift ${pct(bestLift)} · 1 − pred/baseline`
                  : "needs val_baseline_mse"
              }
              tone="ok"
            />
            {dynamics ? (
              <Stat
                label="Latent val"
                value={fmt(last?.val_latent_loss)}
                hint={`persist ${fmt(last?.val_baseline_mse)}`}
              />
            ) : (
              <Stat
                label="Baseline MSE"
                value={fmt(last?.val_baseline_mse)}
                hint="observation reconstruction baseline"
              />
            )}
            {!dynamics && last?.temporal_features_enabled ? (
              <Stat
                label="Gate mean / std"
                value={`${fmt(last?.gate_mean)} / ${fmt(last?.gate_std)}`}
                hint={
                  last?.temporal_coverage != null
                    ? `temporal coverage ${pct(numeric(last.temporal_coverage))}`
                    : "from real training history"
                }
              />
            ) : null}
            {dynamics ? (
              <Stat
                label="Single-step MSE"
                value={fmt(last?.val_single_step_mse)}
                hint={pct(numeric(data[data.length - 1]?.beat_single_step)) + " vs baseline"}
              />
            ) : (
              <Stat
                label="Best validation"
                value={fmt(best?.val_loss)}                hint={bestEpoch !== undefined ? `epoch ${bestEpoch}` : undefined}
              />
            )}
          </div>

          <div className="space-y-1.5">
            <div className="flex justify-between text-[11px] muted">
              <span>Progress</span>
              <span className="tabular-nums">
                {progressEpoch} / {progressMax}
              </span>
            </div>
            <div className="h-1.5 overflow-hidden rounded-full bg-muted">
              <div
                className="h-full rounded-full bg-foreground transition-[width] duration-500"
                style={{
                  width: `${Math.min(100, (progressEpoch / Math.max(1, progressMax)) * 100)}%`,
                }}
              />
            </div>
          </div>

          {!history.length ? (
            <p className="text-sm muted">Waiting for the first completed epoch.</p>
          ) : (
            <>
              <section aria-label="Primary training curves">
                {plot(
                  "Train / Val / Lift",
                  dynamics
                    ? "Left: loss · Right: beat baseline (1 − latent/persistence) · cyan = lift"
                    : "Left: loss · Right: beat baseline (1 − val/baseline) · cyan = lift",
                  [
                    { key: "train_loss", name: "Train", color: CHART.train },
                    { key: "val_loss", name: "Validation", color: CHART.val },
                    {
                      key: "val_baseline_mse",
                      name: dynamics ? "Persistence" : "Baseline",
                      color: CHART.baseline,
                      dash: "5 5",
                    },
                    ...(hasLift
                      ? [
                          {
                            key: "beat_baseline",
                            name: "Beat baseline",
                            color: CHART.lift,
                            yAxisId: "score" as const,
                          },
                        ]
                      : []),
                  ],
                  {
                    height: 360,
                    showScoreAxis: hasLift,
                    hero: true,
                  },
                )}
              </section>

              {dynamics && (
                <div className="space-y-3 rounded-xl border border-border/80 bg-muted/10 p-4">
                  <div className="flex justify-between gap-2">
                    <div>
                      <h3 className="text-sm font-semibold tracking-tight">Training loss composition</h3>
                      <p className="text-xs muted">Weighted train terms at epoch {last?.epoch}</p>
                    </div>
                    <span className="text-xs muted">sum {fmt(total)}</span>
                  </div>
                  <div className="flex h-2.5 overflow-hidden rounded-full bg-muted">
                    {total !== undefined &&
                      total > 0 &&
                      terms.map((term, index) => (
                        <div
                          key={term.name}
                          style={{
                            width: `${((contributions[index] ?? 0) / total) * 100}%`,
                            background: term.color,
                          }}
                        />
                      ))}
                  </div>
                  <div className="grid grid-cols-3 gap-3">
                    {terms.map((term, index) => (
                      <div key={term.name} className="min-w-0">
                        <div className="text-xs" style={{ color: term.color }}>
                          {term.name}
                        </div>
                        <div className="font-semibold tabular-nums">
                          {term.weight === 0 ? "Disabled" : fmt(contributions[index])}
                        </div>
                        <div className="text-xs muted">
                          Raw {term.weight === 0 ? "—" : fmt(term.value)} × {fmt(term.weight)}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              <div className="grid grid-cols-1 gap-3 xl:grid-cols-2">
                {dynamics &&
                  hasLatent &&
                  plot(
                    "Latent prediction vs persistence",
                    "Validation latent rollout MSE against persistence baseline",
                    [
                      { key: "val_latent_loss", name: "Latent val", color: CHART.latent },
                      {
                        key: "val_baseline_mse",
                        name: "Persistence",
                        color: CHART.baseline,
                        dash: "5 5",
                      },
                    ],
                    { height: 250 },
                  )}
                {dynamics &&
                  hasSingle &&
                  plot(
                    "Single-step prediction",
                    "One-step MSE on validation · lower is better",
                    [
                      { key: "val_single_step_mse", name: "Single-step", color: CHART.single },
                      {
                        key: "val_baseline_mse",
                        name: "Persistence",
                        color: CHART.baseline,
                        dash: "5 5",
                      },
                    ],
                    { height: 250 },
                  )}
                {dynamics &&
                  hasClinical &&
                  plot(
                    "Clinical reconstruction",
                    "Multi-step clinical losses · train/val · missing horizons omitted",
                    [
                      { key: "val_clinical_loss", name: "Val clinical", color: CHART.clinical },
                      ...(cw !== undefined && cw > 0
                        ? [
                            {
                              key: "train_clinical_loss",
                              name: "Train clinical",
                              color: CHART.train,
                            },
                            {
                              key: "train_weighted_clinical_loss",
                              name: "Weighted clinical",
                              color: CHART.single,
                            },
                          ]
                        : []),
                      { key: "val_clinical_loss_h1", name: "Val T+1", color: "#0d9488" },
                      { key: "val_clinical_loss_h2", name: "Val T+2", color: "#2563eb" },
                      { key: "val_clinical_loss_h3", name: "Val T+3", color: "#9333ea" },
                      { key: "val_clinical_loss_h4", name: "Val T+4", color: "#ca8a04" },
                      { key: "val_clinical_loss_h5", name: "Val T+5", color: "#ea580c" },
                    ],
                    { height: 280 },
                  )}
                {plot(
                  "Objective gap",
                  "Val − Train · not proof of overfitting by itself",
                  [{ key: "gap", name: "Val − Train", color: CHART.gap }],
                  { height: 250 },
                )}
              </div>
            </>
          )}

          {active.error ? <p role="alert">{active.error}</p> : null}

          <section className="overflow-hidden rounded-lg border border-border" aria-label="Config and log">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border px-2">
              <div role="tablist" aria-label="Meta panels" className="flex min-w-0 flex-wrap">
                <button
                  type="button"
                  role="tab"
                  aria-selected={metaTab === "config"}
                  className={
                    "border-b-2 px-3 py-3 text-sm transition-colors " +
                    (metaTab === "config"
                      ? "border-foreground font-semibold"
                      : "border-transparent muted hover:text-foreground")
                  }
                  onClick={() => setMetaTab("config")}
                >
                  训练配置与产物
                  <span className="ml-2 text-xs font-normal muted">
                    {configEntries.length} config fields
                  </span>
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={metaTab === "log"}
                  className={
                    "border-b-2 px-3 py-3 text-sm transition-colors " +
                    (metaTab === "log"
                      ? "border-foreground font-semibold"
                      : "border-transparent muted hover:text-foreground")
                  }
                  onClick={() => setMetaTab("log")}
                >
                  训练日志
                  <span className="ml-2 text-xs font-normal muted">
                    {log.data?.source ? "live" : "history"}
                  </span>
                </button>
              </div>
              {metaTab === "log" ? (
                <label className="mr-2 flex items-center gap-2 text-xs muted">
                  <input
                    type="checkbox"
                    checked={followLog}
                    onChange={(event) => setFollowLog(event.target.checked)}
                  />
                  Auto-scroll
                </label>
              ) : null}
            </div>

            {metaTab === "config" ? (
              <div className="grid gap-4 p-4 lg:grid-cols-2">
                <section aria-label="训练配置">
                  <h3 className="mb-3 text-sm font-semibold">训练配置</h3>
                  {configEntries.length ? (
                    <dl className="grid gap-x-4 gap-y-2 sm:grid-cols-2">
                      {configEntries.map(([key, value]) => (
                        <div key={key} className="min-w-0">
                          <dt className="text-[11px] muted">{key}</dt>
                          <dd className="truncate text-sm" title={formatConfigValue(value)}>
                            {formatConfigValue(value)}
                          </dd>
                        </div>
                      ))}
                    </dl>
                  ) : (
                    <p className="text-sm muted">Waiting for config.json.</p>
                  )}
                </section>
                <section aria-label="数据与产物">
                  <h3 className="mb-3 text-sm font-semibold">数据与产物</h3>
                  <dl className="space-y-2">
                    <MetaRow label="status" value={statusLabel} mono={false} />
                    <MetaRow
                      label="experiment"
                      value={experimentNameFromOut(active.out)}
                      mono={false}
                    />
                    <MetaRow label="stage / arch" value={`${active.stage} / ${active.architecture}`} />
                    <MetaRow label="dataset" value={String(config?.data ?? active.data ?? "—")} />
                    <MetaRow label="output" value={active.out} />
                    <MetaRow label="run id" value={active.id} />
                    <MetaRow label="started" value={formatStarted(active.started_at)} mono={false} />
                    <MetaRow
                      label="duration"
                      value={
                        elapsedSeconds !== undefined
                          ? `${formatDuration(elapsedSeconds)}` +
                            (avgEpochSeconds !== undefined
                              ? ` · avg ${formatDuration(avgEpochSeconds)}/ep`
                              : "")
                          : "—"
                      }
                      mono={false}
                    />
                    <MetaRow
                      label="batch / mask"
                      value={`${formatConfigValue(config?.batch_size)} / ${formatConfigValue(config?.mask_ratio)}`}
                    />
                    <MetaRow
                      label="dims"
                      value={`h=${formatConfigValue(config?.hidden_dim)} · z=${formatConfigValue(config?.latent_dim)} · in=${formatConfigValue(config?.input_dim)}`}
                    />
                    <MetaRow
                      label="params"
                      value={
                        typeof config?.parameters === "number"
                          ? Number(config.parameters).toLocaleString()
                          : "—"
                      }
                    />
                  </dl>
                </section>
              </div>
            ) : (
              <div>
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border px-4 py-2 text-[11px] muted">
                  <span>
                    {log.data?.source
                      ? `source · ${log.data.source}`
                      : "stdout tee + history fallback · refresh 2s"}
                  </span>
                </div>
                {log.error ? (
                  <p role="alert" className="px-4 py-2 text-sm">
                    {String(log.error)}
                  </p>
                ) : null}
                <pre
                  ref={logRef}
                  className="max-h-[22rem] min-h-[12rem] overflow-auto whitespace-pre-wrap break-all bg-muted/40 p-4 font-mono text-[11px] leading-relaxed"
                >
                  {log.isPending
                    ? "Loading log…"
                    : log.data?.log?.trim()
                      ? log.data.log
                      : "No log yet. New CLI runs tee stdout to train.log; older runs synthesize lines from history.json."}
                </pre>
              </div>
            )}
          </section>

          {metrics.data?.report ? (
            <details>
              <summary className="text-sm font-semibold">Final evaluation report</summary>
              <pre className="mt-2 max-h-96 overflow-auto whitespace-pre-wrap text-xs">
                {JSON.stringify(metrics.data.report, null, 2)}
              </pre>
            </details>
          ) : null}
        </>
      )}
    </section>
  )
}
