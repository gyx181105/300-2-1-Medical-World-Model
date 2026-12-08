import { useEffect, useMemo, useState } from "react"
import { useQuery } from "@tanstack/react-query"
import { useSearchParams } from "react-router-dom"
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

import {
  fetchPatient,
  fetchPatientSummaries,
  mspDatasetLabel,
  mspDatasetPath,
} from "@/lib/msp"
import {
  MSP_FEATURE_KEYS,
  MSP_FEATURE_LABELS,
  MSP_FEATURE_UNITS,
  type MspFeatures,
  type MspTrajectory,
} from "@/types/msp"

const DEFAULT_FEATURES: Array<keyof MspFeatures> = ["afp", "tumor_size_cm"]
const CHART_COLORS = ["#5445de", "#0f766e", "#d97706", "#e11d48", "#475569"]

function fmt(value: number | null | undefined, digits = 2) {
  if (value == null || Number.isNaN(value)) return "—"
  return value.toLocaleString(undefined, { maximumFractionDigits: digits })
}

function treatmentMarkers(traj: MspTrajectory) {
  const byDay = new Map<number, string[]>()
  for (const visit of traj.visits) {
    for (const treatment of visit.treatments ?? []) {
      const day = treatment.days_from_index
      const list = byDay.get(day) ?? []
      list.push(treatment.modality)
      byDay.set(day, list)
    }
  }
  return [...byDay.entries()]
    .sort((a, b) => a[0] - b[0])
    .map(([day, modalities]) => ({
      day,
      label: [...new Set(modalities)].join(" + "),
    }))
}

export default function PatientCoursePage() {
  const [params, setParams] = useSearchParams()
  const [query, setQuery] = useState("")
  const [bclc, setBclc] = useState("all")
  const [etiology, setEtiology] = useState("all")
  const [features, setFeatures] = useState<Array<keyof MspFeatures>>(DEFAULT_FEATURES)
  const [highlightDay, setHighlightDay] = useState<number | null>(null)

  const summaries = useQuery({
    queryKey: ["msp-summaries", mspDatasetPath()],
    queryFn: fetchPatientSummaries,
    staleTime: 60_000,
  })

  const patients = summaries.data?.patients ?? []
  const cohortTotal = summaries.data?.total ?? patients.length
  const listCapped = summaries.data?.capped ?? false
  const bclcOptions = useMemo(
    () => [...new Set(patients.map((p) => p.bclc_stage))].sort(),
    [patients],
  )
  const etiologyOptions = useMemo(
    () => [...new Set(patients.map((p) => p.etiology))].sort(),
    [patients],
  )

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase()
    return patients.filter((p) => {
      if (bclc !== "all" && p.bclc_stage !== bclc) return false
      if (etiology !== "all" && p.etiology !== etiology) return false
      if (!q) return true
      return (
        p.patient_id.toLowerCase().includes(q) ||
        p.etiology.toLowerCase().includes(q) ||
        p.bclc_stage.toLowerCase().includes(q)
      )
    })
  }, [patients, query, bclc, etiology])

  const paramId = params.get("id")
  // Allow deep-link / typed IDs even when the list is capped.
  const selectedId =
    paramId ||
    filtered[0]?.patient_id ||
    patients[0]?.patient_id ||
    ""

  useEffect(() => {
    if (!selectedId) return
    if (params.get("id") === selectedId) return
    setParams({ id: selectedId }, { replace: true })
  }, [params, selectedId, setParams])

  const detail = useQuery({
    queryKey: ["msp-patient", mspDatasetPath(), selectedId],
    queryFn: () => fetchPatient(selectedId),
    enabled: !!selectedId,
  })

  const traj = detail.data
  const summary = patients.find((p) => p.patient_id === selectedId)
  const markers = traj ? treatmentMarkers(traj) : []
  const chartData = useMemo(() => {
    if (!traj) return []
    return traj.visits.map((visit) => {
      const row: Record<string, number | null> = {
        day: visit.observation.days_from_index,
      }
      for (const key of features) {
        row[key] = visit.observation.missing_mask[key]
          ? null
          : visit.observation.features[key]
      }
      return row
    })
  }, [traj, features])

  const error = summaries.error || detail.error

  function toggleFeature(key: keyof MspFeatures) {
    setFeatures((current) => {
      if (current.includes(key)) {
        if (current.length === 1) return current
        return current.filter((item) => item !== key)
      }
      return [...current, key]
    })
  }

  function selectPatient(id: string) {
    setHighlightDay(null)
    setParams({ id })
  }

  return (
    <div className="space-y-5">
      <header>
        <div className="text-xs muted tracking-wider">
          {mspDatasetLabel()} · RESEARCH ONLY
        </div>
        <h1 className="mt-2 text-2xl font-semibold tracking-tight">Patient Course</h1>
        <p className="mt-1 text-xs muted">
          合成 HCC 全病程浏览 · 特征趋势 + 治疗标注 · 对照 Simulation Lab
        </p>
      </header>

      {error && (
        <div role="alert" className="panel p-4 text-sm text-red-500">
          {String(error)}。请确认 Vite 能访问 {mspDatasetPath()}，并重启 Studio dev server。
        </div>
      )}

      <div className="grid gap-5 lg:grid-cols-[280px_minmax(0,1fr)]">
        <aside className="panel flex max-h-[calc(100vh-10rem)] flex-col overflow-hidden">
          <div className="space-y-3 border-b border-border p-4">
            <input
              className="control w-full"
              placeholder="Search ID / BCLC / etiology"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
            <div className="grid grid-cols-2 gap-2">
              <label className="grid gap-1 text-[11px] muted">
                BCLC
                <select
                  className="control"
                  value={bclc}
                  onChange={(e) => setBclc(e.target.value)}
                >
                  <option value="all">All</option>
                  {bclcOptions.map((value) => (
                    <option key={value} value={value}>
                      {value}
                    </option>
                  ))}
                </select>
              </label>
              <label className="grid gap-1 text-[11px] muted">
                Etiology
                <select
                  className="control"
                  value={etiology}
                  onChange={(e) => setEtiology(e.target.value)}
                >
                  <option value="all">All</option>
                  {etiologyOptions.map((value) => (
                    <option key={value} value={value}>
                      {value}
                    </option>
                  ))}
                </select>
              </label>
            </div>
            <p className="text-[11px] muted">
              {summaries.isPending
                ? "Loading cohort…"
                : listCapped
                  ? `${filtered.length} / ${patients.length} loaded · ${cohortTotal.toLocaleString()} total`
                  : `${filtered.length} / ${patients.length} patients`}
            </p>
          </div>

          <ul className="flex-1 overflow-y-auto p-2">
            {filtered.map((patient) => {
              const active = patient.patient_id === selectedId
              return (
                <li key={patient.patient_id}>
                  <button
                    type="button"
                    onClick={() => selectPatient(patient.patient_id)}
                    className={
                      "mb-1 w-full rounded px-3 py-2.5 text-left text-sm transition-colors " +
                      (active
                        ? "bg-sidebar-accent font-medium text-sidebar-accent-foreground"
                        : "text-muted-foreground hover:bg-sidebar-accent/70 hover:text-foreground")
                    }
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono text-[13px]">{patient.patient_id}</span>
                      {patient.progression && (
                        <span className="rounded bg-amber-500/15 px-1.5 py-0.5 text-[10px] text-amber-800 dark:text-amber-300">
                          PD
                        </span>
                      )}
                    </div>
                    <div className="mt-1 text-[11px] muted">
                      {patient.age_at_index}y · {patient.sex} · BCLC {patient.bclc_stage} ·{" "}
                      {patient.etiology}
                    </div>
                    <div className="mt-0.5 text-[11px] muted">
                      {patient.visits} visits · {patient.treatments} Tx · {patient.span_days}d
                    </div>
                  </button>
                </li>
              )
            })}
            {!summaries.isPending && filtered.length === 0 && (
              <li className="p-3 text-xs muted">No patients match filters.</li>
            )}
          </ul>
        </aside>

        <div className="min-w-0 space-y-5">
          {detail.isPending && selectedId && (
            <section className="panel p-5 text-sm muted">Loading {selectedId}…</section>
          )}

          {!selectedId && !summaries.isPending && (
            <section className="panel p-5 text-sm muted">No patient selected.</section>
          )}

          {traj && summary && (
            <>
              <section className="panel p-5">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div>
                    <h2 className="font-mono text-xl font-semibold">{traj.patient.patient_id}</h2>
                    <p className="mt-1 text-xs muted">
                      Index {traj.patient.diagnosis_date} · {traj.patient.data_source} · research
                      only
                    </p>
                  </div>
                  <div className="flex flex-wrap gap-2 text-[11px]">
                    <span className="rounded bg-muted px-2 py-1">
                      BCLC {traj.patient.bclc_stage}
                    </span>
                    <span className="rounded bg-muted px-2 py-1">
                      Child-Pugh {traj.patient.child_pugh}
                    </span>
                    <span className="rounded bg-muted px-2 py-1">{traj.patient.etiology}</span>
                    <span className="rounded bg-muted px-2 py-1">
                      {traj.patient.sex} · {traj.patient.age_at_index}y
                    </span>
                  </div>
                </div>

                <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
                  {[
                    ["Visits", summary.visits],
                    ["Span (days)", summary.span_days],
                    ["Treatments", summary.treatments],
                    ["Progression", summary.progression ? "Yes" : "No"],
                  ].map(([label, value]) => (
                    <div key={label} className="rounded border border-border/70 bg-muted/30 p-3">
                      <div className="text-[11px] muted">{label}</div>
                      <div className="mt-1 text-lg font-semibold tabular-nums">{value}</div>
                    </div>
                  ))}
                </div>
              </section>

              <section className="panel p-5">
                <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <h3 className="text-sm font-semibold">Feature trends</h3>
                    <p className="mt-1 text-[11px] muted">
                      X = days from index · dashed lines = treatments · amber = progression
                    </p>
                  </div>
                  <div className="flex max-w-xl flex-wrap gap-1.5">
                    {MSP_FEATURE_KEYS.map((key) => {
                      const on = features.includes(key)
                      return (
                        <button
                          key={key}
                          type="button"
                          onClick={() => toggleFeature(key)}
                          className={
                            "rounded px-1.5 py-0.5 text-[10px] leading-none border transition-colors " +
                            (on
                              ? "border-[#5445de]/40 bg-[#5445de]/10 text-[#5445de]"
                              : "border-border text-muted-foreground hover:text-foreground")
                          }
                        >
                          {MSP_FEATURE_LABELS[key]}
                        </button>
                      )
                    })}
                  </div>
                </div>

                <ResponsiveContainer width="100%" height={320}>
                  <LineChart data={chartData}>
                    <CartesianGrid stroke="var(--border)" vertical={false} />
                    <XAxis dataKey="day" type="number" domain={["dataMin", "dataMax"]} />
                    <YAxis domain={["auto", "auto"]} />
                    <Tooltip
                      formatter={(value, name) => {
                        const key = String(name) as keyof MspFeatures
                        const unit = MSP_FEATURE_UNITS[key]
                        const label = MSP_FEATURE_LABELS[key] ?? String(name)
                        const num = typeof value === "number" ? value : null
                        return [`${fmt(num)}${unit ? ` ${unit}` : ""}`, label]
                      }}
                      labelFormatter={(day) => `Day ${day}`}
                    />
                    <Legend
                      formatter={(value) =>
                        MSP_FEATURE_LABELS[value as keyof MspFeatures] ?? value
                      }
                    />
                    {markers.map((marker) => (
                      <ReferenceLine
                        key={`tx-${marker.day}`}
                        x={marker.day}
                        stroke="#64748b"
                        strokeDasharray="4 4"
                        label={{
                          value: marker.label,
                          position: "insideTopRight",
                          fill: "#64748b",
                          fontSize: 10,
                        }}
                      />
                    ))}
                    {traj.outcomes
                      .filter((o) => o.occurred)
                      .map((outcome) => (
                        <ReferenceLine
                          key={`out-${outcome.event}-${outcome.days_from_index}`}
                          x={outcome.days_from_index}
                          stroke="#d97706"
                          strokeDasharray="2 2"
                          label={{
                            value: outcome.event,
                            position: "insideTopLeft",
                            fill: "#d97706",
                            fontSize: 10,
                          }}
                        />
                      ))}
                    {highlightDay != null && (
                      <ReferenceLine x={highlightDay} stroke="#5445de" strokeWidth={2} />
                    )}
                    {features.map((key, index) => (
                      <Line
                        key={key}
                        type="linear"
                        dataKey={key}
                        name={key}
                        stroke={CHART_COLORS[index % CHART_COLORS.length]}
                        strokeWidth={2}
                        dot={{ r: 3 }}
                        connectNulls={false}
                        isAnimationActive={false}
                      />
                    ))}
                  </LineChart>
                </ResponsiveContainer>
                {markers.length > 0 && (
                  <p className="mt-3 text-[11px] muted">
                    Treatments:{" "}
                    {markers
                      .map((marker) => `D${marker.day} ${marker.label}`)
                      .join(" · ")}
                  </p>
                )}
              </section>

              <section className="panel overflow-x-auto">
                <div className="border-b border-border p-4">
                  <h3 className="text-sm font-semibold">Visit table</h3>
                  <p className="mt-1 text-[11px] muted">
                    Click a row to highlight the day on the chart. Missing values marked —.
                  </p>
                </div>
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-border text-muted-foreground">
                      <th className="p-3">Visit</th>
                      <th className="p-3">Day</th>
                      <th className="p-3">Δt</th>
                      {features.map((key) => (
                        <th key={key} className="p-3 whitespace-nowrap">
                          {MSP_FEATURE_LABELS[key]}
                          {MSP_FEATURE_UNITS[key]
                            ? ` (${MSP_FEATURE_UNITS[key]})`
                            : ""}
                        </th>
                      ))}
                      <th className="p-3">Treatments</th>
                    </tr>
                  </thead>
                  <tbody>
                    {traj.visits.map((visit) => {
                      const day = visit.observation.days_from_index
                      const active = highlightDay === day
                      const tx =
                        (visit.treatments ?? [])
                          .map(
                            (t) =>
                              `${t.modality} (${fmt(t.dose_intensity, 2)})`,
                          )
                          .join(", ") || "—"
                      return (
                        <tr
                          key={visit.observation.visit_index}
                          className={
                            "cursor-pointer border-t border-border " +
                            (active ? "bg-[#5445de]/8" : "hover:bg-muted/40")
                          }
                          onClick={() =>
                            setHighlightDay((current) => (current === day ? null : day))
                          }
                        >
                          <td className="p-3 tabular-nums">
                            {visit.observation.visit_index}
                          </td>
                          <td className="p-3 tabular-nums">{day}</td>
                          <td className="p-3 tabular-nums">
                            {fmt(visit.observation.delta_t_days, 0)}
                          </td>
                          {features.map((key) => (
                            <td key={key} className="p-3 tabular-nums">
                              {visit.observation.missing_mask[key]
                                ? "—"
                                : fmt(visit.observation.features[key])}
                            </td>
                          ))}
                          <td className="p-3">{tx}</td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </section>

              <section className="panel p-5">
                <h3 className="text-sm font-semibold">Outcomes</h3>
                {traj.outcomes.length === 0 ? (
                  <p className="mt-2 text-xs muted">No outcome events.</p>
                ) : (
                  <ul className="mt-3 space-y-2">
                    {traj.outcomes.map((outcome) => (
                      <li
                        key={`${outcome.event}-${outcome.days_from_index}`}
                        className="flex flex-wrap items-center gap-3 rounded border border-border/70 bg-muted/30 px-3 py-2 text-xs"
                      >
                        <span className="font-medium">{outcome.event}</span>
                        <span className="muted">Day {outcome.days_from_index}</span>
                        <span
                          className={
                            outcome.occurred
                              ? "rounded bg-amber-500/15 px-1.5 py-0.5 text-amber-800 dark:text-amber-300"
                              : "rounded bg-muted px-1.5 py-0.5 muted"
                          }
                        >
                          {outcome.occurred ? "occurred" : "not occurred"}
                        </span>
                        {outcome.notes && <span className="muted">{outcome.notes}</span>}
                      </li>
                    ))}
                  </ul>
                )}
              </section>
            </>
          )}
        </div>
      </div>
    </div>
  )
}
