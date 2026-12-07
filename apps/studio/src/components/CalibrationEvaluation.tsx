import { useState } from "react"
import { useQuery } from "@tanstack/react-query"
import { BarChart, Bar, LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ReferenceLine, ResponsiveContainer } from "recharts"
import MetricCard from "./MetricCard"

type Metrics = { patient_picp: number | null; window_picp: number | null; mpiw: number | null; interval_score: number | null; patient_count?: number; window_count: number }
type Pair = { before: Metrics; after: Metrics }
type Report = { levels: number[]; point_mse: number; point_prediction_unchanged: boolean; overall: Record<string, Pair>; rollout: { horizon: number; intervals: Record<string, Pair>; per_feature: Record<string, Record<string, Pair>> }[] }
type Entry = { id: string; report: Report }
const pct = (v: number | null | undefined) => v == null ? "—" : (v * 100).toFixed(2) + "%"
const num = (v: number | null | undefined) => v == null ? "—" : v.toFixed(4)
const percent = (v: number | null | undefined) => v == null ? null : v * 100
const features = ["afp","alt","ast","tbil","albumin","inr","platelet","creatinine","tumor_size_cm","tumor_number"]

export default function CalibrationEvaluation() {
  const [selected, setSelected] = useState("")
  const [level, setLevel] = useState("90")
  const [metric, setMetric] = useState<"patient_picp" | "window_picp">("patient_picp")
  const query = useQuery({
    queryKey: ["calibration-reports"],
    queryFn: async (): Promise<Entry[]> => {
      const response = await fetch("/api/v1/training/runs/calibration/reports", { cache: "no-store" })
      if (!response.ok) throw new Error("Calibration API: " + response.status)
      return (await response.json()).reports
    },
    refetchInterval: 3000,
  })
  const entries = query.data ?? []
  const entry = entries.find(e => e.id === selected) ?? entries.find(e => e.id === "mwm-c-v01") ?? entries[0]
  const report = entry?.report
  const activeLevel = report?.levels.includes(Number(level)) ? level : String(report?.levels[0] ?? 90)
  const overall = report?.overall[activeLevel]
  if (query.isError) return <div className="panel p-5 text-red-500">{String(query.error)} <button className="control" onClick={() => void query.refetch()}>Retry</button></div>
  if (!report || !overall) return <section className="panel p-10 space-y-3 text-center"><h2 className="font-semibold">Calibration · {query.isPending ? "Loading" : "Awaiting evaluation"}</h2><p className="muted text-sm">等待 C-04 生成 artifacts/mwm-c-v01/evaluation.json。此处不会展示模拟指标。</p><button className="control" onClick={() => void query.refetch()}>Refresh</button></section>
  const widthChange = overall.before.mpiw != null && overall.before.mpiw > 0 && overall.after.mpiw != null ? (overall.after.mpiw / overall.before.mpiw - 1)*100 : null
  const coverageGain = overall.after.patient_picp != null && overall.before.patient_picp != null ? (overall.after.patient_picp-overall.before.patient_picp)*100 : null
  const rollout = report.rollout.map(h => ({ step: "T+" + h.horizon, Gaussian: percent(h.intervals[activeLevel]?.before[metric]), Conformal: percent(h.intervals[activeLevel]?.after[metric]), widthBefore: h.intervals[activeLevel]?.before.mpiw, widthAfter: h.intervals[activeLevel]?.after.mpiw, scoreBefore: h.intervals[activeLevel]?.before.interval_score, scoreAfter: h.intervals[activeLevel]?.after.interval_score }))
  const reliability = [...report.levels].sort((a,b) => a-b).map(l => ({ nominal: l, Ideal: l, Gaussian: percent(report.overall[String(l)]?.before[metric]), Conformal: percent(report.overall[String(l)]?.after[metric]) }))
  return <div className="space-y-5">
    <section className="panel p-4 flex flex-wrap items-center gap-3">
      <div className="mr-auto"><h2 className="font-semibold">Patient-level Conformal Calibration</h2><p className="muted text-xs">Independent synthetic test · normalized clinical space</p></div>
      <select className="control" value={entry.id} onChange={e => setSelected(e.target.value)}>{entries.map(e => <option key={e.id}>{e.id}</option>)}</select>
      <select className="control" value={activeLevel} onChange={e => setLevel(e.target.value)}>{report.levels.map(l => <option key={l} value={l}>{l}% PI</option>)}</select>
      <select className="control" value={metric} onChange={e => setMetric(e.target.value as typeof metric)}><option value="patient_picp">Patient PICP</option><option value="window_picp">Window PICP</option></select>
    </section>
    <div className="grid grid-cols-2 xl:grid-cols-5 gap-3">
      <MetricCard label="Patient PICP" value={pct(overall.after.patient_picp)} description={"Before " + pct(overall.before.patient_picp)} />
      <MetricCard label="Window PICP" value={pct(overall.after.window_picp)} description={"Before " + pct(overall.before.window_picp)} />
      <MetricCard label="MPIW" value={num(overall.after.mpiw)} description={"Before " + num(overall.before.mpiw)} />
      <MetricCard label="Interval Score" value={num(overall.after.interval_score)} description={"Before " + num(overall.before.interval_score)} />
      <MetricCard label="Point MSE" value={num(report.point_mse)} description={report.point_prediction_unchanged ? "Unchanged" : "Not verified"} />
    </div>
    <section className="panel p-4 grid sm:grid-cols-3 gap-3"><MetricCard label="Patient coverage change" value={coverageGain == null ? "—" : `${coverageGain.toFixed(2)} pp`} /><MetricCard label="Width change" value={widthChange == null ? "—" : `${widthChange.toFixed(2)}%`} /><MetricCard label="Interval score change" value={overall.after.interval_score == null || overall.before.interval_score == null ? "—" : num(overall.after.interval_score-overall.before.interval_score)} description="Lower score is better" /><p className="text-xs muted sm:col-span-3">覆盖率改善可能以区间变宽、区间评分升高为代价。请同时评估覆盖率与锐度。</p></section>
    <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
      <section className="panel p-4"><h3 className="text-sm font-medium mb-4">Coverage by Horizon · {metric === "patient_picp" ? "Patient" : "Window"}</h3><ResponsiveContainer width="100%" height={280}><BarChart data={rollout}><CartesianGrid stroke="var(--border)" vertical={false}/><XAxis dataKey="step"/><YAxis domain={[0,100]} unit="%"/><Tooltip/><Legend/><ReferenceLine y={Number(activeLevel)} stroke="#999" strokeDasharray="4 4"/><Bar dataKey="Gaussian" fill="#71717a"/><Bar dataKey="Conformal" fill="#e45454"/></BarChart></ResponsiveContainer></section>
      <section className="panel p-4"><h3 className="text-sm font-medium mb-4">Calibration Reliability</h3><ResponsiveContainer width="100%" height={280}><LineChart data={reliability}><CartesianGrid stroke="var(--border)"/><XAxis dataKey="nominal" type="number" domain={[0,100]} unit="%"/><YAxis domain={[0,100]} unit="%"/><Tooltip/><Legend/><Line dataKey="Ideal" stroke="#999" strokeDasharray="4 4" dot={false}/><Line dataKey="Gaussian" stroke="#71717a"/><Line dataKey="Conformal" stroke="#e45454" strokeWidth={2}/></LineChart></ResponsiveContainer></section>
      {([{title:"Mean Interval Width",before:"widthBefore",after:"widthAfter"},{title:"Interval Score",before:"scoreBefore",after:"scoreAfter"}]).map(c => <section key={c.title} className="panel p-4"><h3 className="text-sm font-medium mb-4">{c.title}</h3><ResponsiveContainer width="100%" height={250}><LineChart data={rollout}><CartesianGrid stroke="var(--border)"/><XAxis dataKey="step"/><YAxis/><Tooltip/><Legend/><Line dataKey={c.before} name="Gaussian" stroke="#71717a"/><Line dataKey={c.after} name="Conformal" stroke="#e45454"/></LineChart></ResponsiveContainer></section>)}
    </div>
    <section className="panel p-4 overflow-x-auto"><h3 className="text-sm font-medium mb-3">Coverage Matrix · Conformal · {activeLevel}%</h3><table className="w-full text-xs text-center"><thead><tr><th className="p-2">Horizon</th>{features.map(f => <th className="p-2" key={f}>{f}</th>)}</tr></thead><tbody>{report.rollout.map(h => <tr key={h.horizon}><th className="p-2">T+{h.horizon}</th>{features.map(f => { const pair = h.per_feature[f]?.[activeLevel]; const v = pair?.after[metric]; return <td key={f} className="p-1"><div className="rounded p-2 tabular-nums" style={{backgroundColor:v == null ? "transparent" : v >= Number(activeLevel)/100 ? "rgba(22,163,74,.20)" : "rgba(220,38,38,.20)"}} title={"Before: "+pct(pair?.before[metric])+" · Patients: "+(pair?.after.patient_count ?? "—")}>{pct(v)}</div></td> })}</tr>)}</tbody></table></section>
    <section className="panel p-4 overflow-x-auto"><h3 className="text-sm font-medium mb-3">Horizon comparison</h3><table className="w-full text-xs text-right"><thead><tr>{["Step","Targets","Patient before","Patient after","Window before","Window after","Width before","Width after","Score before","Score after"].map(s=><th className="p-2" key={s}>{s}</th>)}</tr></thead><tbody>{report.rollout.map(h=>{const p=h.intervals[activeLevel];return <tr key={h.horizon} className="border-t"><td className="p-2">T+{h.horizon}</td><td>{p?.after.window_count ?? "—"}</td><td>{pct(p?.before.patient_picp)}</td><td>{pct(p?.after.patient_picp)}</td><td>{pct(p?.before.window_picp)}</td><td>{pct(p?.after.window_picp)}</td><td>{num(p?.before.mpiw)}</td><td>{num(p?.after.mpiw)}</td><td>{num(p?.before.interval_score)}</td><td>{num(p?.after.interval_score)}</td></tr>})}</tbody></table></section>
    <p className="muted text-xs">Patient PICP 汇总为指标/步长分组宏平均，不代表跨指标、跨步长联合覆盖。区间宽度及评分在标准化空间计算。仅供合成数据科研，不代表临床有效性。</p>
  </div>
}
