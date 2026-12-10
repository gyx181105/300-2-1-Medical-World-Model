import { useMemo, useState } from "react"
import { useQuery } from "@tanstack/react-query"
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts"
import { AlertTriangle, CheckCircle2, CircleSlash, FileWarning } from "lucide-react"

import MetricCard from "../components/MetricCard"

type PatientRow = {
  patient_sn: string
  gender: string | null
  age: string | null
  visit_type: string | null
  main_diagnosis: string | null
  is_hcc_like: boolean
  has_cnlc_stage_text: boolean
  has_hbv_etiology_signal: boolean
  n_inpatient_ids_listed: number
  n_visit_ids_listed: number
  n_distinct_dates_in_row: number
  lab_on_row: {
    item_name: string
    mapped_feature: string | null
    test_result: string
    unit: string
  }
  labs_mentioned_in_narrative: Record<string, boolean>
  treatments_inferred_from_text: string[]
  tumor_size_cm_candidates: number[]
  field_coverage: Record<string, boolean>
}

type FeasibilityReport = {
  source: string
  n_columns: number
  n_patients: number
  mwm_contract: {
    clinical_feature_keys: string[]
    treatment_modalities: string[]
    state: string
    min_visits_for_dynamics: number
  }
  patients: PatientRow[]
  requirements: Record<
    string,
    {
      status: string
      note: string
      [key: string]: unknown
    }
  >
  verdict: {
    can_feed_prepare_dataset_now: boolean
    can_become_training_data_after_etl: boolean
    blockers: string[]
    recommended_next_export: string[]
    schema_gap_summary: {
      have_or_inferable: string[]
      missing_or_collapsed: string[]
    }
  }
  feature_direct_hits: Record<string, number>
  feature_text_hits: Record<string, number>
  treatment_hits: Record<string, number>
}

type ExtractedHit = {
  feature: string
  value: number | null
  raw: string
  censored: string | null
  evidence: string
  source_field: string | null
}

type ExtractPatient = {
  patient_sn: string
  main_diagnosis: string | null
  age: string | null
  gender: string | null
  features: Record<string, number>
  missing_mask: Record<string, boolean>
  extractions: ExtractedHit[]
  treatments: string[]
  treatment_evidence: Record<string, string>
  n_features_observed: number
  coverage: number
  notes: string[]
}

type ExtractReport = {
  source: string
  method: string
  research_only: boolean
  disclaimer: string
  n_patients: number
  clinical_feature_keys: string[]
  mean_feature_coverage: number
  feature_hit_counts: Record<string, number>
  feature_hit_rates: Record<string, number>
  treatment_counts: Record<string, number>
  patients: ExtractPatient[]
}

type TabId = "overview" | "features" | "patients" | "extract" | "gap"

const TABS: { id: TabId; label: string }[] = [
  { id: "overview", label: "结论总览" },
  { id: "features", label: "特征覆盖" },
  { id: "patients", label: "患者切片" },
  { id: "extract", label: "书写抽取" },
  { id: "gap", label: "缺口与导出建议" },
]

const REQUIREMENT_ORDER = [
  "domain_fit",
  "patient_baseline",
  "clinical_features_x_t",
  "treatments_a_t",
  "longitudinal_delta_t",
] as const

const REQUIREMENT_LABELS: Record<string, string> = {
  domain_fit: "域匹配 HCC",
  patient_baseline: "患者基线",
  clinical_features_x_t: "临床特征 x_t",
  treatments_a_t: "治疗 a_t",
  longitudinal_delta_t: "纵向 Δt",
}

const FEATURE_LABELS: Record<string, string> = {
  afp: "AFP",
  alt: "ALT",
  ast: "AST",
  tbil: "TBil",
  albumin: "Albumin",
  inr: "INR",
  platelet: "PLT",
  creatinine: "Cr",
  tumor_size_cm: "Tumor size",
  tumor_number: "Tumor #",
}

/** 图表仅用 primary + slate，避免紫/青绿同屏抢戏 */
const CHART = {
  primary: "#5445de",
  secondary: "#94a3b8",
  grid: "rgba(148, 163, 184, 0.18)",
  tick: "#94a3b8",
  tooltipBg: "hsl(var(--background))",
  tooltipBorder: "hsl(var(--border))",
} as const

function statusTone(status: string): {
  badge: string
  bar: string
  label: string
} {
  if (status.startsWith("good") || status === "ok") {
    return {
      badge: "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300",
      bar: "#0f766e",
      label: "通过",
    }
  }
  if (status.includes("partial") || status.includes("reshape")) {
    return {
      badge: "bg-amber-500/15 text-amber-800 dark:text-amber-200",
      bar: "#d97706",
      label: "部分可用",
    }
  }
  if (status.includes("fail") || status.includes("blocked")) {
    return {
      badge: "bg-rose-500/15 text-rose-700 dark:text-rose-300",
      bar: "#e11d48",
      label: "阻断",
    }
  }
  return {
    badge: "bg-slate-500/10 text-slate-600 dark:text-slate-300",
    bar: "#64748b",
    label: status,
  }
}

async function getJson<T>(url: string): Promise<T> {
  const res = await fetch(url, { cache: "no-store" })
  if (!res.ok) throw new Error(`API ${res.status}`)
  return res.json()
}

function shortId(id: string): string {
  return id.length <= 14 ? id : `${id.slice(0, 10)}…`
}

export default function HospitalDataFeasibility() {
  const [tab, setTab] = useState<TabId>("overview")
  const [selectedPatient, setSelectedPatient] = useState(0)
  const [extractPatient, setExtractPatient] = useState(0)

  const list = useQuery({
    queryKey: ["hospital-reports"],
    queryFn: () =>
      getJson<{ reports: string[]; default: string | null }>(
        "/api/v1/hospital-data/reports"
      ),
  })

  const reportName = list.data?.default ?? "hospital_csv_feasibility.json"

  const report = useQuery({
    queryKey: ["hospital-feasibility", reportName],
    queryFn: () =>
      getJson<FeasibilityReport>(
        `/api/v1/hospital-data/feasibility?report=${encodeURIComponent(reportName)}`
      ),
    enabled: !!list.data?.default || list.isSuccess,
  })

  const extract = useQuery({
    queryKey: ["hospital-narrative-extract"],
    queryFn: () =>
      getJson<ExtractReport>("/api/v1/hospital-data/narrative-extract"),
    enabled: list.isSuccess,
  })

  const data = report.data

  const featureChart = useMemo(() => {
    if (!data) return []
    return data.mwm_contract.clinical_feature_keys.map((key) => ({
      key,
      label: FEATURE_LABELS[key] ?? key,
      direct: data.feature_direct_hits[key] ?? 0,
      narrative: data.feature_text_hits[key] ?? 0,
      directRate:
        (data.requirements.clinical_features_x_t
          ?.direct_fill_rate_per_feature as Record<string, number> | undefined)?.[key] ??
        0,
      narrativeRate:
        (data.requirements.clinical_features_x_t
          ?.narrative_mention_rate_per_feature as Record<string, number> | undefined)?.[
          key
        ] ?? 0,
    }))
  }, [data])

  const treatmentChart = useMemo(() => {
    if (!data) return []
    return Object.entries(data.treatment_hits)
      .map(([key, count]) => ({ key, count }))
      .sort((a, b) => b.count - a.count)
  }, [data])

  const extractChart = useMemo(() => {
    if (!extract.data) return []
    return extract.data.clinical_feature_keys.map((key) => ({
      key,
      label: FEATURE_LABELS[key] ?? key,
      count: extract.data!.feature_hit_counts[key] ?? 0,
      rate: extract.data!.feature_hit_rates[key] ?? 0,
    }))
  }, [extract.data])

  const patient = data?.patients[selectedPatient]

  return (
    <div className="space-y-5">
      <header>
        <div className="text-xs text-muted-foreground tracking-wider">DATA LAB</div>
        <h1 className="mt-1 text-2xl font-semibold tracking-tight">
          医院数据可行性
        </h1>
        <p className="mt-1 text-sm text-muted-foreground">
          附二院样例 CSV ↔ MWM 训练契约（x_t / a_t / Δt）对照
        </p>
      </header>

      {(list.isPending || report.isPending) && (
        <p className="text-sm text-muted-foreground">正在读取分析报告…</p>
      )}

      {(list.error || report.error) && (
        <div className="rounded-md border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-700 dark:text-rose-300">
          无法加载报告。请确认已运行分析脚本，且 Studio 后端在 8001 端口：
          <code className="ml-1 text-xs">
            PYTHONPATH=. python scripts/analyze_hospital_csv.py
          </code>
        </div>
      )}

      {data && (
        <>
          <VerdictBanner data={data} />

          <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
            <MetricCard
              label="Patients"
              value={data.n_patients}
              description={data.source.split("/").pop()}
            />
            <MetricCard
              label="CSV columns"
              value={data.n_columns}
            />
            <MetricCard
              label="HCC 域匹配"
              value={`${Math.round((data.requirements.domain_fit?.hcc_rate as number) * 100)}%`}
              description={`${data.requirements.domain_fit?.hcc_like_patients as number}/${data.n_patients} 人`}
              positive
            />
            <MetricCard
              label="可直接训练"
              value={data.verdict.can_feed_prepare_dataset_now ? "是" : "否"}
              description={
                data.verdict.can_become_training_data_after_etl
                  ? "ETL 后有潜力"
                  : "域不适配"
              }
            />
          </div>

          <div className="flex flex-wrap gap-1 border-b border-border pb-px">
            {TABS.map((t) => (
              <button
                key={t.id}
                type="button"
                onClick={() => setTab(t.id)}
                className={`rounded-t px-3 py-2 text-sm ${
                  tab === t.id
                    ? "border-b-2 border-[#5445de] font-medium text-[#5445de]"
                    : "text-muted-foreground hover:text-foreground"
                }`}
              >
                {t.label}
              </button>
            ))}
          </div>

          {tab === "overview" && (
            <OverviewTab
              data={data}
              featureChart={featureChart}
              treatmentChart={treatmentChart}
            />
          )}
          {tab === "features" && <FeaturesTab featureChart={featureChart} data={data} />}
          {tab === "patients" && (
            <PatientsTab
              data={data}
              selectedPatient={selectedPatient}
              setSelectedPatient={setSelectedPatient}
              patient={patient}
            />
          )}
          {tab === "extract" && (
            <ExtractTab
              extract={extract.data}
              loading={extract.isPending}
              error={extract.error}
              chart={extractChart}
              selected={extractPatient}
              setSelected={setExtractPatient}
            />
          )}
          {tab === "gap" && <GapTab data={data} />}
        </>
      )}
    </div>
  )
}

function VerdictBanner({ data }: { data: FeasibilityReport }) {
  const now = data.verdict.can_feed_prepare_dataset_now
  const later = data.verdict.can_become_training_data_after_etl

  return (
    <div
      className={`rounded-md border px-4 py-4 ${
        now
          ? "border-emerald-500/40 bg-emerald-500/10"
          : later
            ? "border-amber-500/40 bg-amber-500/10"
            : "border-rose-500/40 bg-rose-500/10"
      }`}
    >
      <div className="flex flex-wrap items-start gap-3">
        {now ? (
          <CheckCircle2 className="mt-0.5 size-5 text-emerald-600" />
        ) : later ? (
          <AlertTriangle className="mt-0.5 size-5 text-amber-600" />
        ) : (
          <CircleSlash className="mt-0.5 size-5 text-rose-600" />
        )}
        <div className="min-w-0 flex-1 space-y-2">
          <div className="text-sm font-medium">
            {now
              ? "可直接进入 prepare_dataset"
              : later
                ? "当前不能直接训练 · 经纵向 ETL 后有潜力"
                : "当前不适合作为训练数据"}
          </div>
          <p className="text-xs text-muted-foreground">
            训练契约：{data.mwm_contract.state} · 动力学最少{" "}
            {data.mwm_contract.min_visits_for_dynamics} 次访视
          </p>
          {!now && data.verdict.blockers.length > 0 && (
            <ul className="space-y-1 text-sm">
              {data.verdict.blockers.map((b) => (
                <li key={b} className="flex gap-2">
                  <FileWarning className="mt-0.5 size-3.5 shrink-0 text-rose-500" />
                  <span>{b}</span>
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>
    </div>
  )
}

function OverviewTab({
  data,
  featureChart,
  treatmentChart,
}: {
  data: FeasibilityReport
  featureChart: {
    key: string
    label: string
    direct: number
    narrative: number
  }[]
  treatmentChart: { key: string; count: number }[]
}) {
  return (
    <div className="space-y-5">
      <section className="panel space-y-3 p-4">
        <h2 className="text-sm font-semibold">训练契约检查项</h2>
        <div className="grid gap-2 md:grid-cols-5">
          {REQUIREMENT_ORDER.map((key) => {
            const req = data.requirements[key]
            if (!req) return null
            const tone = statusTone(req.status)
            return (
              <div
                key={key}
                className="rounded-md border border-border bg-background/60 p-3"
              >
                <div className="text-xs text-muted-foreground">
                  {REQUIREMENT_LABELS[key] ?? key}
                </div>
                <div
                  className={`mt-2 inline-flex rounded px-2 py-0.5 text-[11px] font-medium ${tone.badge}`}
                >
                  {tone.label}
                </div>
                <p className="mt-2 line-clamp-3 text-[11px] text-muted-foreground">
                  {req.note}
                </p>
              </div>
            )
          })}
        </div>
      </section>

      <div className="grid gap-4 lg:grid-cols-2">
        <section className="panel p-4">
          <h2 className="mb-3 text-sm font-semibold">
            10 维特征覆盖（人数）
          </h2>
          <div className="h-64" role="img" aria-label="临床特征直接填充与文本提及对比">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={featureChart} margin={{ top: 8, right: 8, left: 0, bottom: 8 }}>
                <CartesianGrid stroke={CHART.grid} vertical={false} />
                <XAxis
                  dataKey="label"
                  tick={{ fontSize: 11, fill: CHART.tick }}
                  axisLine={false}
                  tickLine={false}
                  interval={0}
                  angle={-25}
                  textAnchor="end"
                  height={56}
                />
                <YAxis
                  allowDecimals={false}
                  tick={{ fontSize: 11, fill: CHART.tick }}
                  axisLine={false}
                  tickLine={false}
                  width={28}
                />
                <Tooltip
                  cursor={{ fill: "rgba(148, 163, 184, 0.08)" }}
                  contentStyle={{
                    fontSize: 12,
                    background: CHART.tooltipBg,
                    border: `1px solid ${CHART.tooltipBorder}`,
                    borderRadius: 6,
                  }}
                  formatter={(value, name) => [
                    value as number,
                    name === "direct" ? "行内直接填充" : "病史文本提及",
                  ]}
                />
                <Bar dataKey="direct" name="direct" fill={CHART.primary} barSize={16} radius={[3, 3, 0, 0]} />
                <Bar dataKey="narrative" name="narrative" fill={CHART.secondary} barSize={16} radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="mt-2 flex gap-4 text-[11px] text-muted-foreground">
            <span className="inline-flex items-center gap-1.5">
              <span
                className="inline-block size-2 rounded-sm"
                style={{ background: CHART.primary }}
              />
              行内直接填充
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span
                className="inline-block size-2 rounded-sm"
                style={{ background: CHART.secondary }}
              />
              病史文本提及
            </span>
          </div>
        </section>

        <section className="panel p-4">
          <h2 className="mb-3 text-sm font-semibold">治疗模态推断</h2>
          {treatmentChart.length === 0 ? (
            <p className="text-sm text-muted-foreground">未识别到治疗信号</p>
          ) : (
            <div className="h-64" role="img" aria-label="治疗模态人数">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={treatmentChart}
                  layout="vertical"
                  margin={{ top: 8, right: 16, left: 8, bottom: 8 }}
                >
                  <CartesianGrid stroke={CHART.grid} horizontal={false} />
                  <XAxis
                    type="number"
                    allowDecimals={false}
                    tick={{ fontSize: 11, fill: CHART.tick }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <YAxis
                    type="category"
                    dataKey="key"
                    width={72}
                    tick={{ fontSize: 12, fill: CHART.tick }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <Tooltip
                    cursor={{ fill: "rgba(148, 163, 184, 0.08)" }}
                    contentStyle={{
                      fontSize: 12,
                      background: CHART.tooltipBg,
                      border: `1px solid ${CHART.tooltipBorder}`,
                      borderRadius: 6,
                    }}
                  />
                  <Bar
                    dataKey="count"
                    name="患者数"
                    fill={CHART.primary}
                    barSize={14}
                    radius={[0, 3, 3, 0]}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </section>
      </div>
    </div>
  )
}

function FeaturesTab({
  featureChart,
  data,
}: {
  featureChart: {
    key: string
    label: string
    direct: number
    narrative: number
    directRate: number
    narrativeRate: number
  }[]
  data: FeasibilityReport
}) {
  return (
    <div className="space-y-4">
      <section className="panel overflow-x-auto p-4">
        <h2 className="mb-3 text-sm font-semibold">特征填充明细</h2>
        <table className="w-full min-w-[560px] text-left text-sm">
          <thead>
            <tr className="border-b border-border text-xs text-muted-foreground">
              <th className="py-2 font-medium">Feature</th>
              <th className="py-2 font-medium">行内人数</th>
              <th className="py-2 font-medium">行内率</th>
              <th className="py-2 font-medium">文本提及</th>
              <th className="py-2 font-medium">文本率</th>
              <th className="py-2 font-medium">覆盖条</th>
            </tr>
          </thead>
          <tbody>
            {featureChart.map((row) => (
              <tr key={row.key} className="border-b border-border/60">
                <td className="py-2 font-mono text-xs">{row.key}</td>
                <td className="py-2">{row.direct}</td>
                <td className="py-2">{Math.round(row.directRate * 100)}%</td>
                <td className="py-2">{row.narrative}</td>
                <td className="py-2">{Math.round(row.narrativeRate * 100)}%</td>
                <td className="py-2">
                  <div className="flex h-2 w-36 overflow-hidden rounded bg-slate-200/70 dark:bg-slate-800">
                    <div
                      className="h-full"
                      style={{
                        width: `${Math.min(100, row.directRate * 100)}%`,
                        background: CHART.primary,
                      }}
                      title="direct"
                    />
                    <div
                      className="h-full"
                      style={{
                        width: `${Math.min(
                          100 - row.directRate * 100,
                          Math.max(0, (row.narrativeRate - row.directRate) * 100)
                        )}%`,
                        background: CHART.secondary,
                      }}
                      title="narrative beyond direct"
                    />
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      <p className="text-xs text-muted-foreground">
        {(data.requirements.clinical_features_x_t?.note as string) ?? ""}
      </p>
    </div>
  )
}

function PatientsTab({
  data,
  selectedPatient,
  setSelectedPatient,
  patient,
}: {
  data: FeasibilityReport
  selectedPatient: number
  setSelectedPatient: (i: number) => void
  patient: PatientRow | undefined
}) {
  if (!patient) return null

  const keys = data.mwm_contract.clinical_feature_keys

  return (
    <div className="grid gap-4 lg:grid-cols-[240px_1fr]">
      <section className="panel space-y-1 p-2">
        {data.patients.map((p, i) => (
          <button
            key={p.patient_sn}
            type="button"
            onClick={() => setSelectedPatient(i)}
            className={`w-full rounded px-3 py-2 text-left text-sm ${
              i === selectedPatient
                ? "bg-[#5445de]/10 text-[#5445de]"
                : "hover:bg-muted/60 text-muted-foreground"
            }`}
          >
            <div className="font-mono text-xs">{shortId(p.patient_sn)}</div>
            <div className="mt-0.5 text-[11px]">
              {p.age}岁 · {p.main_diagnosis}
            </div>
          </button>
        ))}
      </section>

      <div className="space-y-4">
        <section className="panel space-y-3 p-4">
          <div className="flex flex-wrap items-start justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold">患者切片</h2>
              <p className="mt-1 font-mono text-xs text-muted-foreground">
                {patient.patient_sn}
              </p>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {patient.is_hcc_like && (
                <span className="rounded bg-emerald-500/15 px-2 py-0.5 text-[11px] text-emerald-700 dark:text-emerald-300">
                  HCC-like
                </span>
              )}
              {patient.has_hbv_etiology_signal && (
                <span className="rounded bg-[#5445de]/10 px-2 py-0.5 text-[11px] text-[#5445de]">
                  HBV
                </span>
              )}
              {patient.has_cnlc_stage_text && (
                <span className="rounded bg-amber-500/15 px-2 py-0.5 text-[11px] text-amber-800 dark:text-amber-200">
                  CNLC 文本
                </span>
              )}
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
            <Stat label="性别" value={patient.gender ?? "—"} />
            <Stat label="年龄" value={patient.age ?? "—"} />
            <Stat label="住院号数" value={String(patient.n_inpatient_ids_listed)} />
            <Stat label="行内日期数" value={String(patient.n_distinct_dates_in_row)} />
          </div>

          <div className="rounded-md border border-border bg-muted/30 px-3 py-2 text-sm">
            <div className="text-xs text-muted-foreground">主诊断 / 就诊</div>
            <div className="mt-1">
              {patient.main_diagnosis} · {patient.visit_type}
            </div>
          </div>

          <div>
            <div className="mb-2 text-xs text-muted-foreground">
              行内检验（宽表通常只留 1 条）
            </div>
            <div className="rounded-md border border-dashed border-border px-3 py-2 text-sm">
              {patient.lab_on_row.item_name || "—"}
              {patient.lab_on_row.test_result
                ? ` = ${patient.lab_on_row.test_result} ${patient.lab_on_row.unit}`
                : ""}
              <div className="mt-1 text-[11px] text-muted-foreground">
                映射到 CLINICAL_FEATURE_KEYS：
                {patient.lab_on_row.mapped_feature ?? "无（不在 10 维内）"}
              </div>
            </div>
          </div>

          <div>
            <div className="mb-2 text-xs text-muted-foreground">
              文本推断治疗
            </div>
            <div className="flex flex-wrap gap-1.5">
              {patient.treatments_inferred_from_text.length === 0 && (
                <span className="text-sm text-muted-foreground">无</span>
              )}
              {patient.treatments_inferred_from_text.map((t) => (
                <span
                  key={t}
                  className="rounded bg-[#5445de]/10 px-2 py-0.5 text-xs text-[#5445de]"
                >
                  {t}
                </span>
              ))}
            </div>
          </div>
        </section>

        <section className="panel p-4">
          <h3 className="mb-3 text-sm font-semibold">特征可用性矩阵</h3>
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-5">
            {keys.map((key) => {
              const inText = patient.labs_mentioned_in_narrative[key]
              const tumorHit =
                key === "tumor_size_cm" && patient.tumor_size_cm_candidates.length > 0
              const ok = Boolean(inText || tumorHit)
              return (
                <div
                  key={key}
                  className={`rounded-md border px-2 py-2 text-center ${
                    ok
                      ? "border-emerald-500/30 bg-emerald-500/10"
                      : "border-border bg-muted/20"
                  }`}
                >
                  <div className="font-mono text-[11px]">{FEATURE_LABELS[key] ?? key}</div>
                  <div className="mt-1 text-[10px] text-muted-foreground">
                    {ok ? "文本/可抽" : "未见"}
                  </div>
                </div>
              )
            })}
          </div>
        </section>
      </div>
    </div>
  )
}

function ExtractTab({
  extract,
  loading,
  error,
  chart,
  selected,
  setSelected,
}: {
  extract: ExtractReport | undefined
  loading: boolean
  error: Error | null
  chart: { key: string; label: string; count: number; rate: number }[]
  selected: number
  setSelected: (i: number) => void
}) {
  if (loading) {
    return <p className="text-sm text-muted-foreground">正在读取书写抽取报告…</p>
  }
  if (error || !extract) {
    return (
      <div className="rounded-md border border-amber-500/40 bg-amber-500/10 px-4 py-3 text-sm">
        尚未生成抽取报告。请运行：
        <code className="mt-1 block text-xs">
          PYTHONPATH=. python scripts/extract_hospital_narrative.py
        </code>
      </div>
    )
  }

  const patient = extract.patients[selected]
  if (!patient) return null

  return (
    <div className="space-y-4">
      <div className="rounded-md border border-amber-500/40 bg-amber-500/10 px-4 py-3 text-sm">
        {extract.disclaimer}
        <div className="mt-1 text-[11px] text-muted-foreground">
          method={extract.method} · research_only={String(extract.research_only)}
        </div>
      </div>

      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <MetricCard
          label="平均特征覆盖"
          value={`${Math.round(extract.mean_feature_coverage * 100)}%`}
          description={`10 维 × ${extract.n_patients} 人`}
        />
        <MetricCard
          label="抽到检验/肿瘤"
          value={Object.values(extract.feature_hit_counts).reduce((a, b) => a + b, 0)}
          description="人次合计"
        />
        <MetricCard
          label="治疗事件类型"
          value={Object.keys(extract.treatment_counts).length}
          description={Object.keys(extract.treatment_counts).join(" / ") || "—"}
        />
        <MetricCard
          label="可对齐 Δt"
          value="否"
          description="数值未绑 visit 时间"
        />
      </div>

      <section className="panel p-4">
        <h2 className="mb-3 text-sm font-semibold">抽取命中（人数）</h2>
        <div className="h-56" role="img" aria-label="书写抽取特征命中人数">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chart} margin={{ top: 8, right: 8, left: 0, bottom: 8 }}>
              <CartesianGrid stroke={CHART.grid} vertical={false} />
              <XAxis
                dataKey="label"
                tick={{ fontSize: 11, fill: CHART.tick }}
                axisLine={false}
                tickLine={false}
                interval={0}
                angle={-25}
                textAnchor="end"
                height={56}
              />
              <YAxis
                allowDecimals={false}
                tick={{ fontSize: 11, fill: CHART.tick }}
                axisLine={false}
                tickLine={false}
                width={28}
              />
              <Tooltip
                cursor={{ fill: "rgba(148, 163, 184, 0.08)" }}
                contentStyle={{
                  fontSize: 12,
                  background: CHART.tooltipBg,
                  border: `1px solid ${CHART.tooltipBorder}`,
                  borderRadius: 6,
                }}
                formatter={(value, _n, item) => [
                  `${value} 人 (${Math.round(((item?.payload as { rate?: number })?.rate ?? 0) * 100)}%)`,
                  "命中",
                ]}
              />
              <Bar dataKey="count" fill={CHART.primary} barSize={18} radius={[3, 3, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>

      <div className="grid gap-4 lg:grid-cols-[240px_1fr]">
        <section className="panel space-y-1 p-2">
          {extract.patients.map((p, i) => (
            <button
              key={p.patient_sn}
              type="button"
              onClick={() => setSelected(i)}
              className={`w-full rounded px-3 py-2 text-left text-sm ${
                i === selected
                  ? "bg-[#5445de]/10 text-[#5445de]"
                  : "text-muted-foreground hover:bg-muted/60"
              }`}
            >
              <div className="font-mono text-xs">{shortId(p.patient_sn)}</div>
              <div className="mt-0.5 text-[11px]">
                覆盖 {Math.round(p.coverage * 100)}% · {p.n_features_observed}/10
              </div>
            </button>
          ))}
        </section>

        <section className="panel space-y-4 p-4">
          <div>
            <h2 className="text-sm font-semibold">
              {patient.main_diagnosis ?? "患者抽取结果"}
            </h2>
            <p className="mt-1 font-mono text-xs text-muted-foreground">
              {patient.patient_sn}
            </p>
          </div>

          <div className="grid grid-cols-2 gap-2 sm:grid-cols-5">
            {extract.clinical_feature_keys.map((key) => {
              const missing = patient.missing_mask[key]
              const hit = patient.extractions.find((e) => e.feature === key)
              return (
                <div
                  key={key}
                  className={`rounded-md border px-2 py-2 text-center ${
                    missing
                      ? "border-border bg-muted/20"
                      : "border-emerald-500/30 bg-emerald-500/10"
                  }`}
                >
                  <div className="font-mono text-[11px]">
                    {FEATURE_LABELS[key] ?? key}
                  </div>
                  <div className="mt-1 text-sm font-medium">
                    {missing
                      ? "—"
                      : `${hit?.censored ?? ""}${hit?.value ?? patient.features[key]}`}
                  </div>
                </div>
              )
            })}
          </div>

          <div>
            <div className="mb-2 text-xs text-muted-foreground">治疗 a_t</div>
            <div className="flex flex-wrap gap-1.5">
              {patient.treatments.length === 0 && (
                <span className="text-sm text-muted-foreground">无</span>
              )}
              {patient.treatments.map((t) => (
                <span
                  key={t}
                  className="rounded bg-[#5445de]/10 px-2 py-0.5 text-xs text-[#5445de]"
                  title={patient.treatment_evidence[t]}
                >
                  {t}
                </span>
              ))}
            </div>
          </div>

          {patient.notes.length > 0 && (
            <ul className="space-y-1 text-xs text-amber-800 dark:text-amber-200">
              {patient.notes.map((n) => (
                <li key={n}>⚠ {n}</li>
              ))}
            </ul>
          )}

          <div className="overflow-x-auto">
            <table className="w-full min-w-[520px] text-left text-sm">
              <thead>
                <tr className="border-b border-border text-xs text-muted-foreground">
                  <th className="py-2 font-medium">Feature</th>
                  <th className="py-2 font-medium">Value</th>
                  <th className="py-2 font-medium">Field</th>
                  <th className="py-2 font-medium">Evidence</th>
                </tr>
              </thead>
              <tbody>
                {patient.extractions.length === 0 && (
                  <tr>
                    <td colSpan={4} className="py-3 text-muted-foreground">
                      未抽到数值特征
                    </td>
                  </tr>
                )}
                {patient.extractions.map((e) => (
                  <tr key={`${e.feature}-${e.raw}`} className="border-b border-border/60">
                    <td className="py-2 font-mono text-xs">{e.feature}</td>
                    <td className="py-2">
                      {e.censored ?? ""}
                      {e.value}
                    </td>
                    <td className="py-2 text-xs text-muted-foreground">
                      {e.source_field ?? "—"}
                    </td>
                    <td className="py-2 text-xs text-muted-foreground">
                      «{e.evidence}»
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </div>
    </div>
  )
}

function GapTab({ data }: { data: FeasibilityReport }) {
  const gap = data.verdict.schema_gap_summary
  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <section className="panel space-y-3 p-4">
        <h2 className="text-sm font-semibold text-emerald-700 dark:text-emerald-300">
          已有 / 可推断
        </h2>
        <ul className="space-y-2 text-sm">
          {gap.have_or_inferable.map((item) => (
            <li key={item} className="flex gap-2">
              <CheckCircle2 className="mt-0.5 size-4 shrink-0 text-emerald-600" />
              <span>{item}</span>
            </li>
          ))}
        </ul>
      </section>

      <section className="panel space-y-3 p-4">
        <h2 className="text-sm font-semibold text-rose-700 dark:text-rose-300">
          缺失 / 被宽表压扁
        </h2>
        <ul className="space-y-2 text-sm">
          {gap.missing_or_collapsed.map((item) => (
            <li key={item} className="flex gap-2">
              <CircleSlash className="mt-0.5 size-4 shrink-0 text-rose-500" />
              <span>{item}</span>
            </li>
          ))}
        </ul>
      </section>

      <section className="panel space-y-3 p-4 lg:col-span-2">
        <h2 className="text-sm font-semibold">建议下次导出</h2>
        <ol className="list-decimal space-y-2 pl-5 text-sm">
          {data.verdict.recommended_next_export.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ol>
      </section>
    </div>
  )
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-md border border-border px-3 py-2">
      <div className="text-[11px] text-muted-foreground">{label}</div>
      <div className="mt-0.5 text-sm font-medium">{value}</div>
    </div>
  )
}
