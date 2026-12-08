import { useState } from "react"
import { useQuery } from "@tanstack/react-query"
import { LineChart, Line, XAxis, YAxis, Tooltip, Legend, ResponsiveContainer, CartesianGrid } from "recharts"

type Feature = { count:number; normalized_rmse:number|null; baseline_rmse:number|null; mae:number|null }
type Metrics = { mse:number; baseline_mse:number; improvement:number|null; masked_count:number; per_feature:Record<string,Feature> }
type Report = { id:string; report:{ split:string; best_epoch:number; dataset_content_verified:boolean; config:{encoder_config:{type:string};decoder_config:{type:string}}; provenance:{protocol_id:string}; metrics:Record<string,Metrics> } }
const fmt=(n:number|null|undefined)=>typeof n==="number"&&Number.isFinite(n)?n.toPrecision(5):"—"
const colors=["#dc2626","#2563eb","#0d9488","#9333ea","#d97706","#0891b2"]
export default function ObservationBenchmark({initialReports=[]}:{initialReports?:string[]}){
  const requested=[...new Set(initialReports.filter(Boolean))].slice(0,6)
  const q=useQuery({queryKey:["observation-benchmark"],queryFn:async()=>{
    const res=await fetch("/api/v1/training/runs/benchmark/observation",{cache:"no-store"})
    if(!res.ok)throw new Error("API "+res.status)
    return (await res.json() as {reports:Report[]}).reports
  },refetchInterval:10000})
  const [group,setGroup]=useState("")
  const [selected,setSelected]=useState<string[]|null>(requested.length?requested:null)
  const [ratio,setRatio]=useState("0.2")
  const all=q.data??[]
  const groups=[...new Set(all.map(r=>r.report.provenance.protocol_id))]
  const target=all.find(r=>requested.includes(r.id))
  const missing=requested.filter(id=>!all.some(r=>r.id===id))
  const active=groups.includes(group)?group:(target?.report.provenance.protocol_id??groups[0])
  const available=all.filter(r=>r.report.provenance.protocol_id===active)
  const runs=available.filter(r=>(selected??available.slice(0,6).map(v=>v.id)).includes(r.id))
  const ratios=["0.1","0.2","0.4"]
  const data=ratios.map(r=>({ratio:Number(r)*100,...Object.fromEntries(runs.map(v=>[v.id,v.report.metrics[r]?.mse])),baseline:runs[0]?.report.metrics[r]?.baseline_mse}))
  const keys=[...new Set(runs.flatMap(r=>Object.keys(r.report.metrics[ratio]?.per_feature??{})))]
  return <div className="space-y-4">
    <section className="panel p-4 space-y-3"><h2 className="text-lg font-semibold">Observation Benchmark</h2>
      <p className="text-xs muted">Masked reconstruction · Shared evaluation masks and normalization · Research only. Reconstruction is not future prediction.</p>
      {!!missing.length&&!q.isPending&&<p role="alert">Requested report{missing.length>1?"s":""} not found: {missing.join(", ")}</p>}
      {q.isPending&&<p>Loading…</p>}{q.error&&<p role="alert">{String(q.error)}</p>}
      {!q.isPending&&!all.length&&<p>Run scripts/benchmark_observation.py to generate reports.</p>}
      {!!groups.length&&<select className="control" value={active} onChange={e=>{setGroup(e.target.value);setSelected(null)}}>{groups.map(g=><option key={g} value={g}>{g.slice(0,12)} · {all.find(r=>r.report.provenance.protocol_id===g)?.report.split}</option>)}</select>}
      <div className="flex flex-wrap gap-4">{available.map(r=><label key={r.id} className="text-sm flex gap-2"><input type="checkbox" checked={runs.includes(r)} disabled={!runs.includes(r)&&runs.length>=6} onChange={e=>setSelected(e.target.checked?[...runs.map(v=>v.id),r.id]:runs.filter(v=>v.id!==r.id).map(v=>v.id))}/>{r.id}</label>)}</div>
      <select className="control" value={ratio} onChange={e=>setRatio(e.target.value)}>{ratios.map(r=><option key={r} value={r}>{Number(r)*100}% masking</option>)}</select>
    </section>
    {!!runs.length&&<>
      <section className="panel overflow-x-auto"><table className="w-full text-xs text-left"><thead><tr>{["Run","Encoder","Decoder","Epoch","MSE","Baseline","Gain","Masked targets","Training data match"].map(k=><th key={k} className="p-3">{k}</th>)}</tr></thead><tbody>{runs.map(r=>{const m=r.report.metrics[ratio];return <tr key={r.id} className="border-t border-border"><td className="p-3">{r.id}</td><td>{r.report.config.encoder_config.type}</td><td>{r.report.config.decoder_config.type}</td><td>{r.report.best_epoch}</td><td>{fmt(m?.mse)}</td><td>{fmt(m?.baseline_mse)}</td><td>{m?.improvement==null?"—":(m.improvement*100).toFixed(1)+"%"}</td><td>{m?.masked_count}</td><td>{r.report.dataset_content_verified?"Recorded match":"Unverified"}</td></tr>})}</tbody></table></section>
      <section className="panel p-4"><h3 className="font-semibold">Masking robustness · Normalized MSE</h3><ResponsiveContainer width="100%" height={300}><LineChart data={data}><CartesianGrid vertical={false}/><XAxis dataKey="ratio" unit="%"/><YAxis/><Tooltip/><Legend/>{runs.map((r,i)=><Line key={r.id} dataKey={r.id} stroke={colors[i]}/>)}<Line dataKey="baseline" stroke="#94a3b8" strokeDasharray="4 4"/></LineChart></ResponsiveContainer></section>
      <section className="panel p-4 overflow-x-auto"><h3 className="font-semibold">Feature reconstruction · NRMSE / raw MAE / count</h3><table className="w-full text-xs text-left"><thead><tr><th className="p-3">Feature</th>{runs.map(r=><th key={r.id}>{r.id}</th>)}</tr></thead><tbody>{keys.map(k=><tr key={k} className="border-t border-border"><td className="p-3">{k}</td>{runs.map(r=>{const f=r.report.metrics[ratio]?.per_feature[k];return <td key={r.id}>{fmt(f?.normalized_rmse)} / {fmt(f?.mae)} / {f?.count??"—"}</td>})}</tr>)}</tbody></table></section>
    </>}
  </div>
}
