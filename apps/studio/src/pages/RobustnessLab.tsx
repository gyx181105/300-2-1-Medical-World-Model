import { useState } from "react"
import { useQuery } from "@tanstack/react-query"
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from "recharts"

type Metric = {horizon?:number;count:number;mse?:number;crps?:number;nll?:number;intervals?:Record<string,{picp:number;mpiw:number}>;per_feature?:Record<string,Metric>}
type Scenario = {rate?:number;masked_feature?:string|null;gap_visits?:number;time_band?:string;history_visits?:number;actual_added_missing_rate?:number;windows?:number;patients?:number;persistence_mse?:number|null;metrics?:{overall:Metric;rollout:Metric[]}|null}
type Report = {task:string;test_patients?:number;eligible_origins?:number;integrity_verified?:boolean;source_checkpoint_sha256?:string;scenarios:Scenario[]}
const tasks=[["MWM-B-05A","Random missing"],["MWM-B-05B","Feature missing"],["MWM-B-05C","Observation gaps"],["MWM-B-05D","Elapsed time"],["MWM-B-05E","History length"]]
const fmt=(n:number|null|undefined)=>typeof n==="number"&&Number.isFinite(n)?n.toFixed(6):"—"
const pct=(n:number|null|undefined)=>typeof n==="number"&&Number.isFinite(n)?(100*n).toFixed(2)+"%":"—"
const label=(s:Scenario)=>s.time_band??(s.history_visits!=null?s.history_visits+" visits":s.gap_visits!=null?s.gap_visits+" gaps":s.rate!=null?pct(s.rate):s.masked_feature??"None")
export default function RobustnessLab(){
  const [task,setTask]=useState(tasks[0][0])
  const [id,setId]=useState("")
  const [metric,setMetric]=useState<"mse"|"crps"|"picp"|"mpiw">("mse")
  const query=useQuery({queryKey:["robustness-reports"],queryFn:async()=>{
    const response=await fetch("/api/v1/training/runs/benchmark/robustness",{cache:"no-store"})
    if(!response.ok)throw new Error("Robustness API "+response.status)
    return (await response.json() as {reports:{id:string;report:Report}[]}).reports
  },refetchInterval:10000})
  const reports=(query.data??[]).filter(r=>r.report.task===task)
  const selected=reports.find(r=>r.id===id)??reports[0]
  const report=selected?.report
  const rows=report?.scenarios??[]
  const value=(m?:Metric)=>metric==="picp"||metric==="mpiw"?m?.intervals?.["90"]?.[metric]:m?.[metric]
  const data=rows.map(s=>({scenario:label(s),model:value(s.metrics?.overall),baseline:metric==="mse"?s.persistence_mse:metric==="picp"?0.9:undefined}))
  const max=Math.max(1e-12,...rows.flatMap(s=>(s.metrics?.rollout??[]).map(m=>value(m)??0)))
  return <section className="space-y-4">
    <div className="panel p-4 space-y-3">
      <h2 className="text-lg font-semibold">Robustness Lab · B-05</h2>
      <p className="text-xs muted">Previously inspected synthetic test cohort · normalized metrics · research only. Different protocols use different eligible origins; do not compare pooled MSE directly across tabs.</p>
      <div className="flex flex-wrap gap-2">{tasks.map(([key,name])=><button key={key} onClick={()=>{setTask(key);setId("")}} className={"px-3 py-2 text-sm rounded-md "+(task===key?"bg-muted font-semibold":"text-muted-foreground")}>{name} · {(query.data??[]).some(r=>r.report.task===key)?"✓":"—"}</button>)}</div>
      {query.isPending&&<p>Loading reports…</p>}{query.error&&<p role="alert">{String(query.error)}</p>}
      {!query.isPending&&!query.error&&!report&&<p className="text-sm muted">No report for this protocol. Run benchmark_robustness.py first.</p>}
      {report&&<><select className="control" value={selected.id} onChange={e=>setId(e.target.value)}>{reports.map(r=><option key={r.id}>{r.id}</option>)}</select>
      <p className="text-xs muted">Patients: {report.test_patients??"—"} · Paired origins: {report.eligible_origins??"—"} · Integrity: {report.integrity_verified?"Passed":"Not verified"}</p></>}
    </div>
    {report&&<>
      <div className="panel p-4 space-y-3"><div className="flex justify-between items-center"><h3 className="font-semibold text-sm">Scenario performance</h3><select className="control" value={metric} onChange={e=>setMetric(e.target.value as typeof metric)}>{["mse","crps","picp","mpiw"].map(m=><option key={m} value={m}>{m.toUpperCase()}{m==="picp"||m==="mpiw"?"90":""}</option>)}</select></div>
      <ResponsiveContainer width="100%" height={300}><LineChart data={data}><CartesianGrid vertical={false} stroke="var(--border)"/><XAxis dataKey="scenario" tick={{fontSize:10}}/><YAxis domain={metric==="picp"?[0,1]:[0,"auto"]}/><Tooltip/><Legend/><Line dataKey="model" name="MWM-U" stroke="#dc2626" strokeWidth={2} connectNulls={false}/>{(metric==="mse"||metric==="picp")&&<Line dataKey="baseline" name={metric==="mse"?"Persistence":"Nominal 90%"} stroke="#64748b" strokeDasharray="5 4" connectNulls={false}/>}</LineChart></ResponsiveContainer></div>
      <div className="panel overflow-x-auto"><table className="w-full text-xs text-left"><thead><tr>{["Scenario","Added missing","Targets","MSE","CRPS","PICP90","MPIW90","Persistence","Gain"].map(h=><th key={h} className="p-3">{h}</th>)}</tr></thead><tbody>{rows.map((s,i)=>{const m=s.metrics?.overall;return <tr key={i} className="border-t border-border"><td className="p-3">{label(s)}</td><td>{pct(s.actual_added_missing_rate)}</td><td>{m?.count??0}</td><td>{fmt(m?.mse)}</td><td>{fmt(m?.crps)}</td><td>{pct(m?.intervals?.["90"]?.picp)}</td><td>{fmt(m?.intervals?.["90"]?.mpiw)}</td><td>{fmt(s.persistence_mse)}</td><td>{m?.mse!=null&&s.persistence_mse!=null&&s.persistence_mse>0?pct(1-m.mse/s.persistence_mse):"—"}</td></tr>})}</tbody></table></div>
      <div className="panel p-4 overflow-x-auto"><h3 className="font-semibold text-sm mb-3">Scenario × prediction horizon · {metric.toUpperCase()}</h3><table className="w-full text-xs"><thead><tr><th className="text-left">Scenario</th>{[1,2,3,4,5].map(h=><th key={h}>T+{h}</th>)}</tr></thead><tbody>{rows.map((s,i)=><tr key={i}><td className="p-2">{label(s)}</td>{[1,2,3,4,5].map(h=>{const m=s.metrics?.rollout.find(v=>v.horizon===h);const v=value(m);return <td key={h} className="p-1 text-center"><div className="rounded p-2" title={"Targets: "+(m?.count??0)} style={{background:v==null?"transparent":metric==="picp"?"rgba(37,99,235,"+(0.08+Math.min(1,Math.abs(v-.9)/.9)*.7)+")":"rgba(220,38,38,"+(0.06+Math.min(1,v/max)*.35)+")"}}>{metric==="picp"?pct(v):fmt(v)}</div></td>})}</tr>)}</tbody></table><p className="text-xs muted mt-2">Empty cells: no valid targets. Hover for target count. Color intensity is local to this report.</p></div>
      <details className="panel p-4"><summary className="text-sm">Provenance</summary><p className="text-xs break-all mt-2">Checkpoint SHA256: {report.source_checkpoint_sha256??"—"}</p></details>
    </>}
  </section>
}
