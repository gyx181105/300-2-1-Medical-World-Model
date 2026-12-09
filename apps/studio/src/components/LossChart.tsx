import { useMemo, useState } from "react"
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

import type { HistoryPoint } from "../types/trading"

interface Props {
  history: HistoryPoint[]
  probabilistic?: boolean
  bestEpoch?: number | null
  config?: Record<string, unknown>
}

const CLINICAL_SERIES = [
  { key: "train_clinical_loss", name: "Train Clinical" },
  { key: "train_weighted_clinical_loss", name: "Weighted Clinical" },
  { key: "val_clinical_loss", name: "Val Clinical" },
  { key: "train_supervised_loss", name: "Train Latent" },
  { key: "val_latent_loss", name: "Val Latent" },
  { key: "train_time_loss", name: "Train Temporal" },
  ...[1, 2, 3, 4, 5].flatMap((h) => [
    { key: `train_clinical_loss_h${h}`, name: `Train Clinical T+${h}` },
    { key: `val_clinical_loss_h${h}`, name: `Val Clinical T+${h}` },
  ]),
] as const

const COLORS = [
  "#71717a",
  "#dc2626",
  "#16a34a",
  "#2563eb",
  "#ca8a04",
  "#7c3aed",
  "#0891b2",
  "#ea580c",
]

function fmtParam(value: unknown) {
  if (value == null) return "—"
  if (typeof value === "number") return Number.isFinite(value) ? String(value) : "—"
  if (typeof value === "string" && value.trim()) return value
  return "—"
}

export default function LossChart({
  history,
  bestEpoch,
  probabilistic = false,
  config,
}: Props) {
  const [mode, setMode] = useState<"objective" | "clinical">("objective")
  const [split, setSplit] = useState<"both" | "train" | "val">("both")

  const availableClinical = useMemo(
    () =>
      CLINICAL_SERIES.filter((series) =>
        history.some((point) => {
          const value = (point as unknown as Record<string, unknown>)[series.key]
          return typeof value === "number"
        }),
      ),
    [history],
  )

  const clinicalLines = availableClinical.filter((series) => {
    if (split === "both") return true
    if (split === "train") return series.key.startsWith("train_")
    return series.key.startsWith("val_")
  })

  const meta = [
    ["Clinical Weight", config?.clinical_weight],
    ["Clinical Horizon", config?.clinical_horizon],
    ["Clinical Decay", config?.clinical_decay],
    ["Clinical Loss Type", config?.clinical_loss_type],
    ["Model Selection", config?.selection_metric],
    ["Observation Checkpoint", config?.observation_checkpoint],
  ] as const

  return (
    <section className="panel p-5 space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold">
            {probabilistic ? "Training & Validation NLL" : "Training & Validation Loss"}
          </h2>
          <p className="text-xs muted mt-1">
            Training objective · Lower is better
          </p>
        </div>
        {!probabilistic && (
          <div className="flex flex-wrap gap-2 text-xs">
            <select className="control" value={mode} onChange={(e) => setMode(e.target.value as typeof mode)}>
              <option value="objective">Objective</option>
              <option value="clinical">Clinical components</option>
            </select>
            {mode === "clinical" && (
              <select className="control" value={split} onChange={(e) => setSplit(e.target.value as typeof split)}>
                <option value="both">Train + Val</option>
                <option value="train">Train only</option>
                <option value="val">Val only</option>
              </select>
            )}
          </div>
        )}
      </div>

      {config && (
        <div className="grid grid-cols-2 md:grid-cols-3 gap-2 text-xs">
          {meta.map(([label, value]) => (
            <div key={label} className="rounded border border-border px-3 py-2">
              <div className="muted">{label}</div>
              <div className="font-mono break-all mt-1">{fmtParam(value)}</div>
            </div>
          ))}
        </div>
      )}

      {history.length === 0 ? (
        <div className="h-72 flex items-center justify-center text-sm muted">
          暂无训练历史
        </div>
      ) : (
        <ResponsiveContainer width="100%" height={320}>
          <LineChart data={history}>
            <CartesianGrid stroke="var(--border)" vertical={false} />
            <XAxis dataKey="epoch" tick={{ fontSize: 11 }} stroke="var(--muted)" />
            <YAxis tick={{ fontSize: 11 }} stroke="var(--muted)" width={65} />
            <Tooltip
              contentStyle={{
                background: "var(--surface)",
                border: "1px solid var(--border)",
                color: "var(--foreground)",
                fontSize: 12,
              }}
            />
            <Legend wrapperStyle={{ fontSize: 12 }} />

            {probabilistic ? (
              <>
                <Line name="Train NLL" type="linear" dataKey="train_nll" stroke="#71717a" strokeWidth={1.8} dot={false} isAnimationActive={false} />
                <Line name="Validation NLL" type="linear" dataKey="val_nll" stroke="#dc2626" strokeWidth={1.8} dot={false} isAnimationActive={false} />
              </>
            ) : mode === "objective" ? (
              <>
                <Line name="Train Loss" type="linear" dataKey="train_loss" stroke="#71717a" strokeWidth={1.8} dot={false} isAnimationActive={false} />
                <Line name="Validation Loss" type="linear" dataKey="val_loss" stroke="#dc2626" strokeWidth={1.8} dot={false} isAnimationActive={false} />
                <Line name="Validation Baseline" type="linear" dataKey="val_baseline_mse" stroke="#a1a1aa" strokeDasharray="5 5" dot={false} isAnimationActive={false} />
              </>
            ) : (
              clinicalLines.map((series, index) => (
                <Line
                  key={series.key}
                  name={series.name}
                  type="linear"
                  dataKey={series.key}
                  stroke={COLORS[index % COLORS.length]}
                  strokeWidth={1.6}
                  dot={false}
                  isAnimationActive={false}
                  connectNulls
                />
              ))
            )}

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
