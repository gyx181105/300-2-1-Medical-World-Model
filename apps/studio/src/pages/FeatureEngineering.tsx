import { useMemo, useState } from "react"
import { useQuery } from "@tanstack/react-query"
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer } from "recharts"

type HistBin = { low: number; high: number; count: number }
type FeatureHistograms = {
  raw: HistBin[]
  raw_p1_p99: HistBin[]
  log1p: HistBin[]
  zscore: HistBin[]
  zscore_log1p?: HistBin[]
  zscore_identity?: HistBin[]
}
type Feature = {
  feature: string
  observed: number
  missing_rate: number
  mean: number | null
  std: number | null
  median: number | null
  outlier_rate: number | null
  normalized_mean: number | null
  normalized_std: number | null
  lag_correlation: number | null
  mean_change_per_day: number | null
  histogram: HistBin[]
  skewness?: number | null
  excess_kurtosis?: number | null
  iqr?: number | null
  p1?: number | null
  p99?: number | null
  min?: number | null
  max?: number | null
  zero_rate?: number | null
  distribution_type?: string
  recommended_transform?: string
  applied_transform?: string
  recommendation_matches_applied?: boolean
  histograms?: FeatureHistograms
  stats_source?: string
}
type Report = {
  patients: number
  visits: number
  transitions: number
  mean_gap_days: number | null
  features: Feature[]
  keys: string[]
  correlation: (number | null)[][]
}

type TabId =
  | "overview"
  | "distribution"
  | "correlation"
  | "temporal"
  | "normalization"
  | "importance"

const TABS: { id: TabId; label: string }[] = [
  { id: "overview", label: "Overview" },
  { id: "distribution", label: "Distribution" },
  { id: "correlation", label: "Correlation" },
  { id: "temporal", label: "Temporal features" },
  { id: "normalization", label: "Normalization" },
  { id: "importance", label: "Feature importance" },
]

const TEMPORAL_GROUPS = [
  { key: "elapsed_time", label: "Elapsed time", dim: 1 },
  { key: "state_change", label: "State change", dim: 20 },
  { key: "historical_trend", label: "Historical trend", dim: 20 },
  { key: "observation_age", label: "Observation age", dim: 10 },
  { key: "treatment_history", label: "Treatment history", dim: 2 },
] as const

const TRANSFORM_BY_KIND: Record<string, string> = {
  elapsed_days: "log1p + zscore",
  delta: "identity + zscore",
  rate_per_day: "signed_log1p + zscore",
  rolling_mean: "identity + zscore",
  rolling_std: "log1p + zscore",
  observation_age_days: "log1p + zscore",
  treatment_age_days: "log1p + zscore",
  cumulative_dose_intensity: "log1p + zscore",
}

const FORMULA_BY_KIND: Record<string, string> = {
  elapsed_days: "Cumulative days since first visit",
  delta: "x_t − last observed value",
  rate_per_day: "(x_t − last observed) / days since last obs",
  rolling_mean: "Mean over last W visits with valid obs",
  rolling_std: "Std over last W visits with valid obs",
  observation_age_days: "Days since last valid observation (0 if observed now)",
  treatment_age_days: "Days since last historical treatment (previous-visit aligned)",
  cumulative_dose_intensity: "Cumulative dose intensity from aligned treatment history",
}

const GROUP_BY_KIND: Record<string, string> = {
  elapsed_days: "elapsed_time",
  delta: "state_change",
  rate_per_day: "state_change",
  rolling_mean: "historical_trend",
  rolling_std: "historical_trend",
  observation_age_days: "observation_age",
  treatment_age_days: "treatment_history",
  cumulative_dose_intensity: "treatment_history",
}

type TemporalCatalogRow = {
  name: string
  kind: string
  group: string
  formula: string
  transform: string
}

function buildTemporalCatalog(clinicalKeys: string[]): TemporalCatalogRow[] {
  const rows: TemporalCatalogRow[] = []
  const push = (name: string) => {
    const kind = name.split(":", 1)[0]
    rows.push({
      name,
      kind,
      group: GROUP_BY_KIND[kind] ?? "unknown",
      formula: FORMULA_BY_KIND[kind] ?? "—",
      transform: TRANSFORM_BY_KIND[kind] ?? "—",
    })
  }
  push("elapsed_days")
  for (const kind of ["delta", "rate_per_day", "rolling_mean", "rolling_std", "observation_age_days"] as const) {
    for (const key of clinicalKeys) push(`${kind}:${key}`)
  }
  push("treatment_age_days")
  push("cumulative_dose_intensity")
  return rows
}

const fmt = (v: number | null | undefined) => (v == null ? "—" : v.toPrecision(4))
const pct = (v: number | null | undefined) =>
  v == null ? "—" : (100 * v).toFixed(2) + "%"

const DIST_TYPE_LABEL: Record<string, string> = {
  right_skew_heavy_tail: "Right-skew · heavy tail",
  mild_right_skew: "Mild right skew",
  left_skew_heavy_tail: "Left-skew · heavy tail",
  mild_left_skew: "Mild left skew",
  heavy_tails: "Heavy tails",
  approx_normal: "Approx. normal",
  insufficient_data: "Insufficient data",
}

const TRANSFORM_LABEL: Record<string, string> = {
  "log1p+zscore": "Log1p + Z-Score",
  zscore: "Z-Score",
}

function chartData(bins: HistBin[] | undefined) {
  return (bins ?? []).map((b) => ({ ...b, label: fmt(b.low) }))
}

function histSpan(bins: HistBin[] | undefined) {
  if (!bins?.length) return null
  return { lo: bins[0].low, hi: bins[bins.length - 1].high }
}

/** Resolve recommended / applied transforms; never silently fall back AFP → plain Z-Score. */
function resolveTransforms(feature: Feature) {
  const skew = feature.skewness
  const nonNeg = feature.min == null || feature.min >= 0
  const heavy =
    feature.distribution_type === "right_skew_heavy_tail" ||
    (skew != null && skew >= 1.0)
  const recommended =
    feature.recommended_transform ??
    (heavy && nonNeg ? "log1p+zscore" : "zscore")
  // FeatureNormalizer: afp uses log1p+zscore when log_afp=True (dataset default).
  const applied =
    feature.applied_transform ??
    (feature.feature === "afp" ? "log1p+zscore" : "zscore")
  return {
    recommended,
    applied,
    matches:
      feature.recommendation_matches_applied ?? recommended === applied,
  }
}

function appliedZHistogram(feature: Feature, applied: string): HistBin[] {
  const h = feature.histograms
  if (!h) return []
  const primary = h.zscore ?? []
  if (applied !== "log1p+zscore") return primary
  // Guard: identity Z of raw AFP spans far beyond ~±4; prefer explicit log1p Z hist.
  const span = histSpan(primary)
  if (span && span.hi > 8 && (h.zscore_log1p?.length ?? 0) > 0) {
    return h.zscore_log1p!
  }
  return primary.length ? primary : (h.zscore_log1p ?? [])
}

async function get<T>(url: string): Promise<T> {
  const res = await fetch(url)
  if (!res.ok) throw new Error("API " + res.status)
  return res.json()
}

export default function FeatureEngineering() {
  const [dataset, setDataset] = useState("")
  const [feature, setFeature] = useState("")
  const [tab, setTab] = useState<TabId>("overview")
  const [temporalWindow, setTemporalWindow] = useState(3)
  const [catalogOpen, setCatalogOpen] = useState(false)
  const [distZoom, setDistZoom] = useState<"p1_p99" | "full">("p1_p99")
  const [distLogY, setDistLogY] = useState(false)

  const files = useQuery({
    queryKey: ["feature-datasets"],
    queryFn: () => get<{ datasets: string[] }>("/api/v1/features/datasets"),
  })
  const active = dataset || files.data?.datasets[0] || ""
  const report = useQuery({
    queryKey: ["feature-analysis", "diag-v2", active],
    queryFn: () =>
      get<Report>("/api/v1/features/analysis?dataset=" + encodeURIComponent(active)),
    enabled: !!active,
    staleTime: Infinity,
  })
  const d = report.data
  const selected = d?.features.find((f) => f.feature === feature) ?? d?.features[0]
  const clinicalKeys = d?.keys
  const nClinical = clinicalKeys?.length ?? 10
  const temporalDim = 5 * nClinical + 3
  const catalog = useMemo(
    () =>
      buildTemporalCatalog(
        clinicalKeys?.length
          ? clinicalKeys
          : [
              "afp",
              "alt",
              "ast",
              "tbil",
              "albumin",
              "inr",
              "platelet",
              "creatinine",
              "tumor_size_cm",
              "tumor_number",
            ]
      ),
    [clinicalKeys]
  )
  const catalogStats = useQuery({
    queryKey: ["temporal-catalog", active, temporalWindow],
    queryFn: () =>
      get<{
        visits: number
        rows: {
          feature: string
          count: number
          coverage: number
          mean: number | null
          std: number | null
        }[]
      }>(
        "/api/v1/features/temporal?dataset=" +
          encodeURIComponent(active) +
          "&window=" +
          temporalWindow
      ),
    enabled: !!active && catalogOpen,
    staleTime: Infinity,
    retry: false,
  })
  const statsByName = useMemo(() => {
    const map = new Map<
      string,
      { coverage: number; mean: number | null; std: number | null; count: number }
    >()
    for (const row of catalogStats.data?.rows ?? []) {
      map.set(row.feature, {
        coverage: row.coverage,
        mean: row.mean,
        std: row.std,
        count: row.count,
      })
    }
    return map
  }, [catalogStats.data])

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-2xl font-semibold">Feature Engineering</h1>
        <p className="text-sm text-muted-foreground">
          Dataset analysis & feature strategy · Read-only · Training lives in Training Center
        </p>
      </div>

      <div className="flex flex-wrap items-center gap-3">
        <select
          className="rounded border bg-background p-2 text-sm"
          value={active}
          onChange={(e) => {
            setDataset(e.target.value)
            setFeature("")
            setCatalogOpen(false)
          }}
        >
          {!active && <option value="">Select a compiled dataset</option>}
          {files.data?.datasets.map((n) => (
            <option key={n}>{n}</option>
          ))}
        </select>
        <button
          className="rounded border px-3 py-2 text-sm"
          disabled={!active || report.isFetching}
          onClick={() => report.refetch()}
        >
          Re-analyze
        </button>
      </div>

      {files.isError && <p>Failed to load dataset list.</p>}
      {!active && !files.isLoading && !files.isError && (
        <p>Compile a training dataset into artifacts/datasets/ first.</p>
      )}
      {report.isFetching && <p>Analyzing training set…</p>}
      {report.isError && <p>Analysis failed: {String(report.error)}</p>}

      {active && (
        <>
          <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
            <div className="rounded-lg border p-4">
              <div className="text-xs text-muted-foreground">Training Patients</div>
              <div className="mt-2 text-2xl font-semibold tabular-nums">
                {d ? d.patients.toLocaleString() : "—"}
              </div>
            </div>
            <div className="rounded-lg border p-4">
              <div className="text-xs text-muted-foreground">Clinical Features</div>
              <div className="mt-2 text-2xl font-semibold tabular-nums">
                {d ? d.keys.length : "—"}
              </div>
              <div className="mt-1 text-[11px] text-muted-foreground">base clinical inputs</div>
            </div>
            <button
              type="button"
              className={
                "rounded-lg border p-4 text-left transition-colors " +
                (catalogOpen ? "border-primary bg-primary/5" : "hover:bg-muted/40")
              }
              onClick={() => setCatalogOpen((v) => !v)}
            >
              <div className="text-xs text-muted-foreground">Candidate Temporal Features</div>
              <div className="mt-2 text-2xl font-semibold tabular-nums">{temporalDim}</div>
              <div className="mt-1 text-[11px] text-muted-foreground">
                derived · not visit count · click to {catalogOpen ? "collapse" : "expand"}
              </div>
            </button>
            <div className="rounded-lg border p-4">
              <div className="text-xs text-muted-foreground">Temporal Feature Groups</div>
              <div className="mt-2 text-2xl font-semibold tabular-nums">5</div>
              <div className="mt-1 text-[11px] text-muted-foreground">
                N_temporal = 5×N_clinical + 3
              </div>
            </div>
          </div>

          {catalogOpen && (
            <section className="space-y-3 rounded-lg border p-4">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div>
                  <h2 className="font-medium">Candidate temporal feature catalog</h2>
                  <p className="mt-1 text-xs text-muted-foreground">
                    {temporalDim} derived features from {nClinical} clinical inputs, visit
                    timing, and treatment history — not {temporalDim} time points. Candidates may
                    be enabled/disabled per training experiment.
                  </p>
                </div>
                <select
                  className="rounded border bg-background p-2 text-sm"
                  value={temporalWindow}
                  onChange={(e) => setTemporalWindow(Number(e.target.value))}
                >
                  {[2, 3, 5, 8, 12].map((n) => (
                    <option key={n} value={n}>
                      Window {n} visits
                    </option>
                  ))}
                </select>
              </div>
              <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-5">
                {TEMPORAL_GROUPS.map((g) => (
                  <div key={g.key} className="rounded border px-3 py-2 text-xs">
                    <div className="text-muted-foreground">{g.label}</div>
                    <div className="mt-1 text-lg font-semibold tabular-nums">
                      {g.key === "elapsed_time" || g.key === "treatment_history"
                        ? g.dim
                        : g.key === "observation_age"
                          ? nClinical
                          : 2 * nClinical}
                    </div>
                  </div>
                ))}
              </div>
              {catalogStats.isFetching && (
                <p className="text-sm text-muted-foreground">Loading coverage & distribution…</p>
              )}
              {catalogStats.isError && (
                <p className="text-sm">Failed to load stats: {String(catalogStats.error)}</p>
              )}
              <div className="max-h-[28rem] overflow-auto">
                <table className="w-full whitespace-nowrap text-left text-xs">
                  <thead className="sticky top-0 bg-background">
                    <tr className="border-b">
                      {[
                        "Feature",
                        "Group",
                        "Formula",
                        "Normalization",
                        "Coverage",
                        "Mean",
                        "Std",
                      ].map((k) => (
                        <th key={k} className="p-2">
                          {k}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {catalog.map((row) => {
                      const stats = statsByName.get(row.name)
                      const groupLabel =
                        TEMPORAL_GROUPS.find((g) => g.key === row.group)?.label ?? row.group
                      return (
                        <tr key={row.name} className="border-t">
                          <td className="p-2 font-medium">{row.name}</td>
                          <td className="p-2 text-muted-foreground">{groupLabel}</td>
                          <td className="max-w-xs whitespace-normal p-2 text-muted-foreground">
                            {row.formula}
                          </td>
                          <td className="p-2">{row.transform}</td>
                          <td className="p-2 tabular-nums">
                            {stats ? pct(stats.coverage) : "—"}
                          </td>
                          <td className="p-2 tabular-nums">{fmt(stats?.mean)}</td>
                          <td className="p-2 tabular-nums">{fmt(stats?.std)}</td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            </section>
          )}

          <div className="flex flex-wrap gap-1 border-b">
            {TABS.map((item) => (
              <button
                key={item.id}
                type="button"
                className={
                  "border-b-2 px-3 py-2 text-sm transition-colors " +
                  (tab === item.id
                    ? "border-primary text-foreground"
                    : "border-transparent text-muted-foreground hover:text-foreground")
                }
                onClick={() => setTab(item.id)}
              >
                {item.label}
              </button>
            ))}
          </div>

          {tab === "overview" && d && (
            <section className="space-y-4">
              <div className="grid grid-cols-2 gap-3 lg:grid-cols-5">
                {Object.entries({
                  "Training patients": d.patients,
                  Visits: d.visits,
                  Features: d.keys.length,
                  "State transitions": d.transitions,
                  "Mean gap (days)": fmt(d.mean_gap_days),
                }).map(([k, v]) => (
                  <div key={k} className="rounded-lg border p-4">
                    <div className="text-xs text-muted-foreground">{k}</div>
                    <div className="mt-2 text-2xl font-semibold tabular-nums">
                      {v.toLocaleString()}
                    </div>
                  </div>
                ))}
              </div>
              <section className="rounded-lg border p-4">
                <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                  <h2 className="font-medium">Feature quality snapshot</h2>
                  <button
                    type="button"
                    className="rounded border px-3 py-1.5 text-sm"
                    onClick={() => setTab("normalization")}
                  >
                    Open before / after normalization →
                  </button>
                </div>
                <div className="overflow-auto">
                  <table className="w-full whitespace-nowrap text-left text-xs">
                    <thead>
                      <tr>
                        {["Feature", "Observed", "Missing rate", "Mean", "Std", "Median"].map(
                          (k) => (
                            <th key={k} className="p-2">
                              {k}
                            </th>
                          )
                        )}
                      </tr>
                    </thead>
                    <tbody>
                      {d.features.map((f) => (
                        <tr key={f.feature} className="border-t">
                          <td className="p-2">
                            <button
                              className="underline"
                              onClick={() => {
                                setFeature(f.feature)
                                setTab("distribution")
                              }}
                            >
                              {f.feature}
                            </button>
                          </td>
                          {[
                            f.observed,
                            pct(f.missing_rate),
                            fmt(f.mean),
                            fmt(f.std),
                            fmt(f.median),
                          ].map((v, i) => (
                            <td key={i} className="p-2 tabular-nums">
                              {v}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <p className="mt-2 text-xs text-muted-foreground">
                  Raw clinical stats only here. Side-by-side raw vs normalized comparison is on the
                  Normalization tab (clinical + temporal).
                </p>
              </section>
            </section>
          )}

          {tab === "distribution" && d && selected && (
            <DistributionDiagnosis
              feature={selected}
              keys={d.keys}
              onSelect={setFeature}
              zoom={distZoom}
              setZoom={setDistZoom}
              logY={distLogY}
              setLogY={setDistLogY}
            />
          )}

          {tab === "correlation" && d && (
            <section className="rounded-lg border p-4">
              <h2 className="mb-3 font-medium">Pearson correlation</h2>
              <div className="overflow-auto">
                <table className="text-xs">
                  <thead>
                    <tr>
                      <th />
                      {d.keys.map((k) => (
                        <th key={k} className="p-2">
                          {k}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {d.correlation.map((row, i) => (
                      <tr key={d.keys[i]}>
                        <th className="p-2 text-left">{d.keys[i]}</th>
                        {row.map((v, j) => (
                          <td
                            key={j}
                            className="p-2 text-center tabular-nums"
                            style={{
                              backgroundColor:
                                v == null
                                  ? undefined
                                  : v >= 0
                                    ? "rgba(37,99,235," + Math.abs(v) * 0.35 + ")"
                                    : "rgba(220,38,38," + Math.abs(v) * 0.35 + ")",
                            }}
                          >
                            {v == null ? "—" : v.toFixed(2)}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}

          {tab === "temporal" && (
            <TemporalTab
              dataset={active}
              window={temporalWindow}
              setWindow={setTemporalWindow}
              clinical={d}
            />
          )}

          {tab === "normalization" && (
            <NormalizationTab
              dataset={active}
              clinical={d}
              window={temporalWindow}
              setWindow={setTemporalWindow}
            />
          )}

          {tab === "importance" && <Importance dataset={active} />}
        </>
      )}
    </div>
  )
}

function MiniHist({
  title,
  subtitle,
  data,
  logY,
  fill,
}: {
  title: string
  subtitle: string
  data: HistBin[]
  logY: boolean
  fill: string
}) {
  const rows = chartData(data).map((b) => ({
    ...b,
    count: logY ? Math.log1p(b.count) : b.count,
    rawCount: b.count,
  }))
  return (
    <div className="rounded-lg border p-3">
      <div className="text-sm font-medium">{title}</div>
      <div className="mb-2 text-[11px] text-muted-foreground">{subtitle}</div>
      <div className="h-44">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={rows}>
            <XAxis dataKey="label" tick={{ fontSize: 10 }} interval="preserveStartEnd" />
            <YAxis tick={{ fontSize: 10 }} />
            <Tooltip
              formatter={(value, _name, item) => {
                const raw =
                  typeof item?.payload?.rawCount === "number"
                    ? item.payload.rawCount
                    : value
                return [logY ? raw : value, "count"]
              }}
            />
            <Bar dataKey="count" fill={fill} />
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  )
}

function DistributionDiagnosis({
  feature,
  keys,
  onSelect,
  zoom,
  setZoom,
  logY,
  setLogY,
}: {
  feature: Feature
  keys: string[]
  onSelect: (k: string) => void
  zoom: "p1_p99" | "full"
  setZoom: (z: "p1_p99" | "full") => void
  logY: boolean
  setLogY: (v: boolean) => void
}) {
  const h = feature.histograms
  const rawBins =
    zoom === "p1_p99"
      ? (h?.raw_p1_p99 ?? feature.histogram)
      : (h?.raw ?? feature.histogram)
  const logBins = h?.log1p ?? []
  const { recommended, applied, matches } = resolveTransforms(feature)
  const zBins = appliedZHistogram(feature, applied)
  const distLabel =
    DIST_TYPE_LABEL[feature.distribution_type ?? ""] ??
    feature.distribution_type ??
    "—"

  const metrics: { label: string; en: string; value: string }[] = [
    { label: "均值", en: "Mean", value: fmt(feature.mean) },
    { label: "中位数", en: "Median", value: fmt(feature.median) },
    { label: "标准差", en: "Std", value: fmt(feature.std) },
    { label: "偏度", en: "Skewness", value: fmt(feature.skewness) },
    { label: "超额峰度", en: "Excess Kurtosis", value: fmt(feature.excess_kurtosis) },
    { label: "四分位距", en: "IQR", value: fmt(feature.iqr) },
    { label: "P1", en: "Percentile", value: fmt(feature.p1) },
    { label: "P99", en: "Percentile", value: fmt(feature.p99) },
    { label: "异常值比例", en: "Outlier Rate", value: pct(feature.outlier_rate) },
    { label: "零值比例", en: "Zero Rate", value: pct(feature.zero_rate) },
    { label: "缺失率", en: "Missing Rate", value: pct(feature.missing_rate) },
    {
      label: "范围",
      en: "Min–Max",
      value: `${fmt(feature.min)} · ${fmt(feature.max)}`,
    },
  ]

  return (
    <section className="space-y-4">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 className="font-medium">Feature Distribution Analysis</h2>
          <p className="mt-1 text-xs text-muted-foreground">
            特征分布诊断 · {feature.feature.toUpperCase()} · Training set only · display zoom
            does not drop training samples
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <select
            className="rounded border bg-background p-2 text-sm"
            value={feature.feature}
            onChange={(e) => onSelect(e.target.value)}
          >
            {keys.map((k) => (
              <option key={k}>{k}</option>
            ))}
          </select>
          <select
            className="rounded border bg-background p-2 text-sm"
            value={zoom}
            onChange={(e) => setZoom(e.target.value as "p1_p99" | "full")}
          >
            <option value="p1_p99">Raw zoom: P1–P99</option>
            <option value="full">Raw zoom: full range</option>
          </select>
          <button
            type="button"
            className={
              "rounded border px-3 py-2 text-sm " + (logY ? "bg-muted" : "")
            }
            onClick={() => setLogY(!logY)}
          >
            {logY ? "Y: log1p(count)" : "Y: linear count"}
          </button>
        </div>
      </div>

      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-lg border p-3">
          <div className="text-[11px] text-muted-foreground">分布类型 · Distribution</div>
          <div className="mt-1 text-sm font-medium">{distLabel}</div>
        </div>
        <div className="rounded-lg border p-3">
          <div className="text-[11px] text-muted-foreground">推荐变换 · Recommended</div>
          <div className="mt-1 text-sm font-medium">
            {TRANSFORM_LABEL[recommended] ?? recommended}
          </div>
          {recommended === "log1p+zscore" && (
            <div className="mt-1 text-[11px] text-muted-foreground">
              Heavy right tail · compress before Z-Score
            </div>
          )}
        </div>
        <div className="rounded-lg border p-3">
          <div className="text-[11px] text-muted-foreground">实际算法 · Applied</div>
          <div className="mt-1 text-sm font-medium">
            {TRANSFORM_LABEL[applied] ?? applied}
          </div>
          <div className="mt-1 text-[11px] text-muted-foreground">
            {matches
              ? "Matches recommendation"
              : "Differs from recommendation — confirm via Benchmark"}
          </div>
        </div>
        <div className="rounded-lg border p-3">
          <div className="text-[11px] text-muted-foreground">统计量来源 · Stats source</div>
          <div className="mt-1 text-sm font-medium">Training Set Only</div>
        </div>
      </div>

      <div className="grid gap-3 lg:grid-cols-3">
        <MiniHist
          title="01 · Raw"
          subtitle={
            zoom === "p1_p99"
              ? "原始分布 · P1–P99 display range"
              : "原始分布 · full min–max (long tails pile into edge bins)"
          }
          data={rawBins}
          logY={logY}
          fill="#64748b"
        />
        <MiniHist
          title="02 · Log1p"
          subtitle="x′ = ln(1+x) · compresses heavy right tails"
          data={logBins}
          logY={logY}
          fill="#0f766e"
        />
        <MiniHist
          title={
            applied === "log1p+zscore"
              ? "03 · Log1p + Z-Score (applied)"
              : "03 · Z-Score (applied)"
          }
          subtitle={
            applied === "log1p+zscore"
              ? "Model input · log1p then train-set Z-Score (not raw Z-Score)"
              : "Model input after identity Z-Score"
          }
          data={zBins}
          logY={logY}
          fill="#1d4ed8"
        />
      </div>

      <section className="rounded-lg border p-4">
        <h3 className="mb-3 text-sm font-medium">Diagnosis metrics · 诊断指标</h3>
        <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
          {metrics.map((m) => (
            <div key={m.en + m.label} className="rounded border px-3 py-2">
              <div className="text-[11px] text-muted-foreground">
                {m.label} · {m.en}
              </div>
              <div className="mt-1 text-sm font-medium tabular-nums">{m.value}</div>
            </div>
          ))}
        </div>
        <p className="mt-3 text-xs text-muted-foreground">
          Skewness is a heuristic for transform choice, not a hard training gate. Extreme
          values inflate MSE; Log1p + Z-Score reduces scale domination while preserving
          rank. Confirm any change with Benchmark / ablation — do not auto-rewrite the
          dataset from this page.
        </p>
      </section>
    </section>
  )
}

function TemporalTab({
  dataset,
  window,
  setWindow,
  clinical,
}: {
  dataset: string
  window: number
  setWindow: (n: number) => void
  clinical: Report | undefined
}) {
  const q = useQuery({
    queryKey: ["temporal", dataset, window],
    queryFn: () =>
      get<{
        visits: number
        rows: {
          feature: string
          count: number
          coverage: number
          mean: number | null
          std: number | null
        }[]
        groups?: Record<string, number>
      }>(
        "/api/v1/features/temporal?dataset=" +
          encodeURIComponent(dataset) +
          "&window=" +
          window
      ),
    enabled: false,
    retry: false,
  })

  const groupCounts = useMemo(() => {
    if (q.data?.groups) return q.data.groups
    return Object.fromEntries(TEMPORAL_GROUPS.map((g) => [g.key, g.dim]))
  }, [q.data])

  return (
    <div className="space-y-4">
      <section className="rounded-lg border p-4 space-y-3">
        <h2 className="font-medium">Temporal feature construction · FE-007</h2>
        <p className="text-xs text-muted-foreground">
          Current and historical observations only. Window is visit count. This is diagnosis —
          it does not rewrite the dataset or launch temporal-enhanced training.
        </p>
        <div className="flex flex-wrap gap-2">
          <select
            disabled={q.isFetching}
            className="rounded border bg-background p-2 text-sm"
            value={window}
            onChange={(e) => setWindow(Number(e.target.value))}
          >
            {[2, 3, 5, 8, 12].map((n) => (
              <option key={n} value={n}>
                {n} visits
              </option>
            ))}
          </select>
          <button
            disabled={q.isFetching}
            className="rounded border px-3 py-2 text-sm"
            onClick={() => q.refetch()}
          >
            Compute temporal features
          </button>
        </div>
        {q.isFetching && <p>Computing…</p>}
        {q.isError && <p>Failed: {String(q.error)}</p>}
      </section>

      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
        {TEMPORAL_GROUPS.map((g) => (
          <div key={g.key} className="rounded-lg border p-4">
            <div className="text-xs text-muted-foreground">{g.label}</div>
            <div className="mt-2 text-2xl font-semibold tabular-nums">
              {groupCounts[g.key] ?? g.dim}
            </div>
            <div className="mt-1 text-xs text-muted-foreground">features</div>
          </div>
        ))}
      </div>

      {q.data && (
        <section className="rounded-lg border p-4">
          <p className="mb-3 text-sm">
            Candidate features {q.data.rows.length} · training visits{" "}
            {q.data.visits.toLocaleString()}
          </p>
          <div className="max-h-96 overflow-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr>
                  {["Feature", "Count", "Coverage", "Mean", "Std"].map((k) => (
                    <th key={k} className="p-2">
                      {k}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {q.data.rows.map((r) => (
                  <tr key={r.feature} className="border-t">
                    <td className="p-2">{r.feature}</td>
                    <td className="p-2 tabular-nums">{r.count}</td>
                    <td className="p-2 tabular-nums">{pct(r.coverage)}</td>
                    <td className="p-2 tabular-nums">{fmt(r.mean)}</td>
                    <td className="p-2 tabular-nums">{fmt(r.std)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {clinical && (
        <section className="rounded-lg border p-4">
          <h2 className="mb-3 font-medium">Clinical temporal diagnosis</h2>
          <p className="mb-3 text-xs text-muted-foreground">
            Adjacent-visit correlation is not model feature importance; mean daily change only
            uses pairs where both observations are valid.
          </p>
          <table className="w-full text-left text-sm">
            <thead>
              <tr>
                <th>Feature</th>
                <th>Adjacent-visit correlation</th>
                <th>Mean change per day</th>
              </tr>
            </thead>
            <tbody>
              {clinical.features.map((f) => (
                <tr className="border-t" key={f.feature}>
                  <td className="py-2">{f.feature}</td>
                  <td>{fmt(f.lag_correlation)}</td>
                  <td>{fmt(f.mean_change_per_day)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}
    </div>
  )
}

function NormalizationTab({
  dataset,
  clinical,
  window,
  setWindow,
}: {
  dataset: string
  clinical: Report | undefined
  window: number
  setWindow: (n: number) => void
}) {
  const q = useQuery({
    queryKey: ["temporal-normalization", dataset, window],
    queryFn: () =>
      get<{
        visits: number
        version: string
        rows: {
          feature: string
          transform: string
          count: number
          coverage: number
          raw_mean: number | null
          raw_std: number | null
          normalized_mean: number | null
          normalized_std: number | null
        }[]
      }>(
        "/api/v1/features/temporal-normalization?dataset=" +
          encodeURIComponent(dataset) +
          "&window=" +
          window
      ),
    enabled: !!dataset,
    staleTime: Infinity,
    retry: false,
  })

  return (
    <div className="space-y-4">
      <p className="text-sm text-muted-foreground">
        Side-by-side <span className="text-foreground">Before</span> (raw) vs{" "}
        <span className="text-foreground">After</span> (normalized). Clinical uses the dataset
        normalizer; temporal uses Train Z-Score ({q.data?.version ?? "…"}).
      </p>

      <section className="rounded-lg border p-4">
        <h2 className="mb-3 font-medium">1 · Clinical features</h2>
        {clinical ? (
          <div className="overflow-auto">
            <table className="w-full whitespace-nowrap text-left text-xs">
              <thead>
                <tr className="border-b">
                  <th className="p-2" rowSpan={2}>
                    Feature
                  </th>
                  <th className="p-2 text-center" colSpan={2}>
                    Before
                  </th>
                  <th className="p-2 text-center" colSpan={2}>
                    After
                  </th>
                  <th className="p-2" rowSpan={2}>
                    Missing
                  </th>
                </tr>
                <tr>
                  <th className="p-2">Mean</th>
                  <th className="p-2">Std</th>
                  <th className="p-2">Mean</th>
                  <th className="p-2">Std</th>
                </tr>
              </thead>
              <tbody>
                {clinical.features.map((f) => (
                  <tr key={f.feature} className="border-t">
                    <td className="p-2 font-medium">{f.feature}</td>
                    <td className="p-2 tabular-nums">{fmt(f.mean)}</td>
                    <td className="p-2 tabular-nums">{fmt(f.std)}</td>
                    <td className="bg-muted/40 p-2 tabular-nums">
                      {fmt(f.normalized_mean)}
                    </td>
                    <td className="bg-muted/40 p-2 tabular-nums">
                      {fmt(f.normalized_std)}
                    </td>
                    <td className="p-2 tabular-nums">{pct(f.missing_rate)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="text-sm text-muted-foreground">Run Re-analyze to load clinical stats.</p>
        )}
      </section>

      <section className="rounded-lg border p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="font-medium">2 · Temporal features</h2>
          <div className="flex flex-wrap gap-2">
            <select
              disabled={q.isFetching}
              className="rounded border bg-background p-2 text-sm"
              value={window}
              onChange={(e) => setWindow(Number(e.target.value))}
            >
              {[2, 3, 5, 8, 12].map((n) => (
                <option key={n} value={n}>
                  {n} visits
                </option>
              ))}
            </select>
            <button
              disabled={q.isFetching}
              className="rounded border px-3 py-2 text-sm"
              onClick={() => q.refetch()}
            >
              Refresh
            </button>
          </div>
        </div>
        <p className="text-xs text-muted-foreground">
          Loaded automatically when you open this tab. Diagnosis only — training config stays in
          Training Center / Algorithm Lab.
        </p>
        {q.isFetching && <p>Computing temporal before / after…</p>}
        {q.isError && <p>Failed: {String(q.error)}</p>}
        {q.data && (
          <>
            <p className="text-sm">
              {q.data.rows.length} features · {q.data.visits.toLocaleString()} visits ·{" "}
              {q.data.version}
            </p>
            <div className="max-h-[28rem] overflow-auto">
              <table className="w-full whitespace-nowrap text-left text-xs">
                <thead className="sticky top-0 bg-background">
                  <tr className="border-b">
                    <th className="p-2" rowSpan={2}>
                      Feature
                    </th>
                    <th className="p-2" rowSpan={2}>
                      Transform
                    </th>
                    <th className="p-2 text-center" colSpan={2}>
                      Before
                    </th>
                    <th className="p-2 text-center" colSpan={2}>
                      After
                    </th>
                  </tr>
                  <tr>
                    <th className="p-2">Mean</th>
                    <th className="p-2">Std</th>
                    <th className="p-2">Mean</th>
                    <th className="p-2">Std</th>
                  </tr>
                </thead>
                <tbody>
                  {q.data.rows.map((r) => (
                    <tr key={r.feature} className="border-t">
                      <td className="p-2 font-medium">{r.feature}</td>
                      <td className="p-2 text-muted-foreground">{r.transform}</td>
                      <td className="p-2 tabular-nums">{fmt(r.raw_mean)}</td>
                      <td className="p-2 tabular-nums">{fmt(r.raw_std)}</td>
                      <td className="bg-muted/40 p-2 tabular-nums">
                        {fmt(r.normalized_mean)}
                      </td>
                      <td className="bg-muted/40 p-2 tabular-nums">
                        {fmt(r.normalized_std)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}
      </section>
    </div>
  )
}

type ImportanceReport = {
  patients: number
  baseline_mse: number
  targets: number
  horizon_visits: number
  ig_completeness_error: number
  rows: {
    feature: string
    permutation_delta: number
    permutation_std: number
    changed: number
    ig_abs: number
  }[]
  heatmap: number[][]
}
type MIReport = {
  keys: string[]
  horizon_visits: number
  rows: { feature: string; mi: (number | null)[]; counts: number[] }[]
}

function Importance({ dataset }: { dataset: string }) {
  const [checkpoint, setCheckpoint] = useState("")
  const [horizon, setHorizon] = useState(1)
  const [limit, setLimit] = useState(64)
  const files = useQuery({
    queryKey: ["feature-checkpoints"],
    queryFn: () => get<{ checkpoints: string[] }>("/api/v1/features/checkpoints"),
  })
  const params = "dataset=" + encodeURIComponent(dataset) + "&horizon=" + horizon
  const result = useQuery({
    queryKey: ["importance", dataset, checkpoint, horizon, limit],
    queryFn: () =>
      get<ImportanceReport>(
        "/api/v1/features/importance?" +
          params +
          "&checkpoint=" +
          encodeURIComponent(checkpoint) +
          "&limit=" +
          limit
      ),
    enabled: false,
    retry: false,
  })
  const mi = useQuery({
    queryKey: ["mi", dataset, horizon],
    queryFn: () => get<MIReport>("/api/v1/features/mutual-information?" + params),
    enabled: false,
    retry: false,
  })
  const d = result.data
  const busy = result.isFetching || mi.isFetching
  const max = Math.max(1e-12, ...(d?.heatmap.flat() ?? []))

  return (
    <section className="space-y-4 rounded-lg border p-4">
      <h2 className="font-medium">Model feature importance · FE-005</h2>
      <p className="text-xs text-muted-foreground">
        Permutation and integrated gradients use the validation set with fixed future clinical
        targets; mutual information uses the training set only. Prediction horizon is visit
        count, not a fixed number of days.
      </p>
      <div className="flex flex-wrap gap-2">
        <select
          disabled={busy}
          className="max-w-full rounded border bg-background p-2 text-sm"
          value={checkpoint}
          onChange={(e) => setCheckpoint(e.target.value)}
        >
          <option value="">Select MWM-D best.pt (full model)</option>
          {files.data?.checkpoints.map((p) => (
            <option key={p}>{p}</option>
          ))}
        </select>
        <select
          disabled={busy}
          className="rounded border bg-background p-2 text-sm"
          value={horizon}
          onChange={(e) => setHorizon(Number(e.target.value))}
        >
          {[1, 2, 3, 4, 5].map((h) => (
            <option key={h} value={h}>
              Future {h} visit{h === 1 ? "" : "s"}
            </option>
          ))}
        </select>
        <select
          disabled={busy}
          className="rounded border bg-background p-2 text-sm"
          value={limit}
          onChange={(e) => setLimit(Number(e.target.value))}
        >
          {[16, 32, 64, 128].map((n) => (
            <option key={n} value={n}>
              {n} patients
            </option>
          ))}
        </select>
        <button
          disabled={!checkpoint || busy}
          className="rounded border px-3 py-2 text-sm disabled:opacity-40"
          onClick={() => result.refetch()}
        >
          Run model attribution
        </button>
        <button
          disabled={busy}
          className="rounded border px-3 py-2 text-sm disabled:opacity-40"
          onClick={() => mi.refetch()}
        >
          Compute mutual information
        </button>
      </div>
      {busy && <p className="text-sm">Running CPU analysis, please wait…</p>}
      {files.isError && <p>Failed to load model list</p>}
      {(result.isError || mi.isError) && (
        <p className="text-sm">Analysis failed: {String(result.error || mi.error)}</p>
      )}
      {d && (
        <>
          <p className="text-sm">
            Validation patients {d.patients} · Baseline MSE {fmt(d.baseline_mse)} · Valid
            targets {d.targets} · IG completeness error {fmt(d.ig_completeness_error)}
          </p>
          <h3 className="text-sm font-medium">
            Permutation importance (MSE delta; negative values kept)
          </h3>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={[...d.rows].sort((a, b) => b.permutation_delta - a.permutation_delta)}
              >
                <XAxis dataKey="feature" interval={0} angle={-25} height={65} textAnchor="end" />
                <YAxis />
                <Tooltip />
                <Bar dataKey="permutation_delta" fill="#64748b" />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="overflow-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr>
                  {[
                    "Feature",
                    "MSE delta",
                    "Repeat std",
                    "Times changed",
                    "IG abs contribution",
                  ].map((k) => (
                    <th key={k}>{k}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {[...d.rows]
                  .sort((a, b) => b.permutation_delta - a.permutation_delta)
                  .map((f) => (
                    <tr key={f.feature} className="border-t">
                      <td className="py-2">{f.feature}</td>
                      <td>{fmt(f.permutation_delta)}</td>
                      <td>{fmt(f.permutation_std)}</td>
                      <td>{f.changed}</td>
                      <td>{fmt(f.ig_abs)}</td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>
          <h3 className="text-sm font-medium">Integrated gradients · visit-position heatmap</h3>
          <div className="overflow-auto">
            <table className="text-xs">
              <thead>
                <tr>
                  <th />
                  {d.heatmap[0]?.map((_, j) => (
                    <th key={j} className="p-1">
                      V{j + 1}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {d.heatmap.map((row, i) => (
                  <tr key={i}>
                    <th className="p-1 text-left">{d.rows[i].feature}</th>
                    {row.map((v, j) => (
                      <td
                        key={j}
                        title={fmt(v)}
                        className="min-w-5 p-2"
                        style={{
                          backgroundColor: "rgba(37,99,235," + (v / max) * 0.85 + ")",
                        }}
                      />
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
      {mi.data && (
        <>
          <h3 className="text-sm font-medium">Training-set mutual information matrix (nats)</h3>
          <div className="overflow-auto">
            <table className="text-xs">
              <thead>
                <tr>
                  <th>Input / future target</th>
                  {mi.data.keys.map((k) => (
                    <th key={k} className="p-2">
                      {k}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {mi.data.rows.map((r) => (
                  <tr key={r.feature}>
                    <th className="p-2 text-left">{r.feature}</th>
                    {r.mi.map((v, j) => (
                      <td
                        key={j}
                        title={"Valid pairs " + r.counts[j]}
                        className="p-2"
                        style={{
                          backgroundColor:
                            v == null
                              ? undefined
                              : "rgba(37,99,235," + Math.min(0.65, v / 3) + ")",
                        }}
                      >
                        {fmt(v)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
      <p className="text-xs text-muted-foreground">
        Attribution is not clinical causation; low importance does not mean a feature can be
        deleted. Temporal-enhanced training is configured in Training Center / Algorithm Lab.
      </p>
    </section>
  )
}
