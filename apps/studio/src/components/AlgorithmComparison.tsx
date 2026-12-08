import { useState } from "react"
import { Link } from "react-router-dom"
import { useQuery } from "@tanstack/react-query"

const base="/api/v1/algorithm-jobs"
const algorithms=["mlp","residual","time_gated_residual","neural_ode"]
type Job={id:string;comparison_id:string;kind?:string;status:string;epoch?:number;max_epochs?:number;error?:string;report_id?:string;depends_on?:string;config:{algorithm?:string;run?:string;stage?:string}}
async function api<T>(path:string,body?:unknown):Promise<T>{
  const r=await fetch(base+path,body===undefined?{cache:"no-store"}:{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)})
  if(!r.ok)throw new Error(await r.text())
  return r.json()
}

function reportsPath(
  reportIds:string[],
  stage:"dynamics"|"observation"="dynamics",
  comparisonId?:string,
){
  const ids=[...new Set(reportIds.filter(Boolean))].slice(0,5)
  const params=new URLSearchParams({tab:stage})
  if(ids.length===1)params.set("report",ids[0])
  if(ids.length>1)params.set("reports",ids.join(","))
  if(comparisonId)params.set("comparison",comparisonId)
  return `/benchmark?${params.toString()}`
}

export default function AlgorithmComparison({initialGroup=""}:{initialGroup?:string}){
  const sources=useQuery({queryKey:["comparison-sources"],queryFn:()=>api<{datasets:string[];runs:{id:string;stage:string}[]}>("/benchmark/sources")})
  const jobs=useQuery({queryKey:["comparison-jobs"],queryFn:()=>api<{jobs:Job[]}>("/comparison/jobs"),refetchInterval:2000})
  const [data,setData]=useState("")
  const [obs,setObs]=useState("")
  const [chosen,setChosen]=useState(algorithms)
  const [config,setConfig]=useState({epochs:100,batch_size:32,lr:0.001,patience:15,rollout_steps:3,clinical_weight:0.1,time_weight:0,tau_days:30,step_days:30})
  const [device,setDevice]=useState("auto")
  const [group,setGroup]=useState(initialGroup)
  const [selected,setSelected]=useState("")
  const [busy,setBusy]=useState(false)
  const [error,setError]=useState("")
  const datasets=sources.data?.datasets??[]
  const observations=(sources.data?.runs??[]).filter(r=>r.stage==="observation")
  const activeData=datasets.includes(data)?data:datasets[0]??""
  const activeObs=observations.some(r=>r.id===obs)?obs:observations[0]?.id??""
  const all=jobs.data?.jobs??[]
  const groups=[...new Set(all.map(j=>j.comparison_id))]
  const activeGroup=groups.includes(group)?group:groups[0]
  const rows=all.filter(j=>j.comparison_id===activeGroup)
  const completedReports=rows
    .filter(j=>j.kind==="benchmark"&&j.status==="completed")
    .map(j=>({id:j.report_id??j.id,stage:(j.config.stage==="observation"?"observation":"dynamics") as "dynamics"|"observation"}))
  const completedIds=completedReports.map(r=>r.id)
  const openStage=completedReports[0]?.stage??"dynamics"
  const openHref=completedIds.length?reportsPath(completedIds,openStage,activeGroup):""
  const log=useQuery({queryKey:["comparison-log",selected],queryFn:()=>api<{log:string}>("/"+selected+"/log"),enabled:!!selected,refetchInterval:2000})
  async function submit(){
    setBusy(true);setError("")
    try{const result=await api<{comparison_id:string}>("/comparison/create",{...config,stage:"dynamics",algorithms:chosen,data:activeData,observation:activeObs,device});setGroup(result.comparison_id);await jobs.refetch()}
    catch(e){setError(String(e))}finally{setBusy(false)}
  }
  return <div className="space-y-4">
    <section className="panel p-5 space-y-4">
      <h2 className="font-semibold">Controlled Algorithm Comparison</h2>
      <p className="text-xs muted">Shared frozen Observation, dataset and training settings. Each architecture trains independently, then runs the existing validation Benchmark. Seed inherited from Observation. Research only.</p>
      <div className="grid gap-3 md:grid-cols-2">
        <label>Dataset<select className="control w-full" value={activeData} onChange={e=>setData(e.target.value)}>{datasets.map(d=><option key={d}>{d}</option>)}</select></label>
        <label>Frozen Observation<select className="control w-full" value={activeObs} onChange={e=>setObs(e.target.value)}>{observations.map(o=><option key={o.id}>{o.id}</option>)}</select></label>
        {Object.entries(config).map(([k,v])=><label key={k} className="text-sm">{k.replaceAll("_"," ")}<input className="control w-full" type="number" step="any" min={0} value={v} onChange={e=>setConfig(c=>({...c,[k]:Number(e.target.value)}))}/></label>)}
        <label>Device<select className="control w-full" value={device} onChange={e=>setDevice(e.target.value)}>{["auto","cpu","mps","cuda"].map(d=><option key={d}>{d}</option>)}</select></label>
      </div>
      <div className="grid gap-2 sm:grid-cols-2">{algorithms.map(a=><label key={a} className="border border-border rounded-md p-3 flex gap-2"><input type="checkbox" checked={chosen.includes(a)} onChange={e=>setChosen(c=>e.target.checked?[...c,a]:c.filter(x=>x!==a))}/>{a}</label>)}</div>
      <p className="text-xs muted">{chosen.length} training jobs + {chosen.length} validation jobs · exponential time gate · sequential execution</p>
      <button className="control" disabled={busy||chosen.length<2||!activeData||!activeObs||all.some(j=>["queued","running","stopping","unknown"].includes(j.status))} onClick={()=>void submit()}>Run comparison ({chosen.length})</button>
      {(error||sources.error||jobs.error)&&<p role="alert">{error||String(sources.error||jobs.error)}</p>}
    </section>
    <section className="panel p-5 space-y-3 overflow-x-auto">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 className="font-semibold">Experiment matrix</h2>
        {openHref&&(
          <Link className="control" to={openHref}>
            Open in Benchmark Center ({completedIds.length})
          </Link>
        )}
      </div>
      <select className="control" value={activeGroup??""} onChange={e=>setGroup(e.target.value)}>{groups.map(g=><option key={g}>{g}</option>)}</select>
      <table className="w-full text-xs text-left"><thead><tr>{["Algorithm","Training","Epoch","Validation","Report","Logs"].map(k=><th key={k} className="p-2">{k}</th>)}</tr></thead><tbody>{rows.filter(j=>j.kind!=="benchmark").map(j=>{const b=rows.find(v=>v.depends_on===j.id);const reportId=b?.report_id??b?.id;const stage=b?.config.stage==="observation"?"observation":"dynamics";const href=reportId&&b?.status==="completed"?reportsPath(completedIds.length?completedIds:[reportId],stage,activeGroup):"";return <tr key={j.id} className="border-t border-border"><td className="p-2">{j.config.algorithm}</td><td>{j.status}</td><td>{j.epoch??0}/{j.max_epochs??"—"}</td><td>{b?.status??"—"}</td><td className="break-all">{href?(<Link className="text-[#5445de] underline-offset-2 hover:underline" to={href}>{reportId}</Link>):"—"}{(j.error||b?.error)&&<p role="alert">{j.error||b?.error}</p>}</td><td className="flex flex-wrap gap-2"><button className="control" onClick={()=>setSelected(j.id)}>Train</button>{b&&<button className="control" onClick={()=>setSelected(b.id)}>Eval</button>}{href&&<Link className="control" to={href}>View Report</Link>}</td></tr>})}</tbody></table>
      <p className="text-xs muted">Opening Benchmark Center preselects all completed validation reports from this comparison (up to 5) under the shared protocol group.</p>
    </section>
    {selected&&<section className="panel p-4"><h3>Job log</h3><pre className="text-xs whitespace-pre-wrap break-all max-h-96 overflow-auto">{log.data?.log??""}</pre></section>}
  </div>
}
