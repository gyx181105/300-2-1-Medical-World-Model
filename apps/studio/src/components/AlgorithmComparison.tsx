import { useState } from "react"
import { Link } from "react-router-dom"
import { useQuery } from "@tanstack/react-query"

const base="/api/v1/algorithm-jobs"
const algorithms=["mlp","residual","time_gated_residual","neural_ode"]
type Job={id:string;comparison_id:string;kind?:string;status:string;epoch?:number;max_epochs?:number;error?:string;report_id?:string;depends_on?:string;config:{algorithm?:string;encoder?:string;decoder?:string;run?:string;stage?:string}}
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
  const [stage,setStage]=useState<"observation"|"dynamics">("observation")
  const [encoders,setEncoders]=useState(["gru","lstm","mlp"])
  const [decoders,setDecoders]=useState(["mlp","linear"])
  const [chosen,setChosen]=useState(algorithms)
  const count=stage==="observation"?encoders.length*decoders.length:chosen.length
  const [config,setConfig]=useState({mask_ratio:0.2,epochs:100,batch_size:32,lr:0.001,patience:15,rollout_steps:3,clinical_weight:0.1,time_weight:0,tau_days:30,step_days:30})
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
    try{const result=await api<{comparison_id:string}>("/comparison/create",{...config,stage,encoders,decoders,algorithms:chosen,data:activeData,observation:activeObs,device});setGroup(result.comparison_id);await jobs.refetch()}
    catch(e){setError(String(e))}finally{setBusy(false)}
  }
  return <div className="space-y-4">
    <section className="panel p-5 space-y-4">
      <h2 className="font-semibold">Controlled Algorithm Comparison</h2>
      <p className="text-xs muted">Train independent architectures with shared settings, then automatically evaluate on the validation split. Research only.</p>
      <div className="grid gap-3 sm:grid-cols-2">{(["observation","dynamics"] as const).map(v=><button key={v} aria-pressed={stage===v} className={"rounded-lg border p-4 text-left "+(stage===v?"border-current bg-muted":"border-border")} onClick={()=>setStage(v)}><div className="font-semibold">{v==="observation"?"Observation":"Dynamics"}</div><div className="text-xs muted mt-1">{v==="observation"?"Compare encoder and decoder combinations":"Compare disease evolution algorithms"}</div></button>)}</div>
      <h3 className="text-sm font-semibold">1. Data and model</h3>
      <div className="grid gap-3 md:grid-cols-2">
        <label>Dataset<select className="control w-full" value={activeData} onChange={e=>setData(e.target.value)}>{datasets.map(d=><option key={d}>{d}</option>)}</select></label>
        {stage==="dynamics"&&<label>Frozen Observation<select className="control w-full" value={activeObs} onChange={e=>setObs(e.target.value)}>{observations.map(o=><option key={o.id}>{o.id}</option>)}</select><span className="text-xs muted">Shared fixed encoder and decoder.</span></label>}
        </div>
      <h3 className="text-sm font-semibold">2. Training settings</h3>
      <div className="grid gap-3 md:grid-cols-3">
        {Object.entries(config).filter(([k])=>stage==="observation"?["epochs","batch_size","lr","patience","mask_ratio"].includes(k):k!=="mask_ratio").map(([k,v])=><label key={k} className="text-sm">{k.replaceAll("_"," ")}<input className="control w-full" type="number" step="any" min={0} value={v} onChange={e=>setConfig(c=>({...c,[k]:Number(e.target.value)}))}/></label>)}
        <label>Device<select className="control w-full" value={device} onChange={e=>setDevice(e.target.value)}>{["auto","cpu","mps","cuda"].map(d=><option key={d}>{d}</option>)}</select></label>
      </div>
      <h3 className="text-sm font-semibold">3. Select architectures</h3>
      {stage==="observation"?<div className="grid gap-3 sm:grid-cols-2">{([{title:"Encoder",values:["gru","lstm","mlp"],selected:encoders,set:setEncoders},{title:"Decoder",values:["mlp","linear"],selected:decoders,set:setDecoders}]).map(g=><div key={g.title} className="rounded-lg border border-border p-3 space-y-2"><h4 className="font-medium">{g.title}</h4>{g.values.map(v=><label key={v} className="flex items-center gap-2 p-2"><input type="checkbox" checked={g.selected.includes(v)} onChange={e=>g.set(old=>e.target.checked?[...old,v]:old.filter(x=>x!==v))}/>{v.toUpperCase()}</label>)}</div>)}</div>:<div className="grid gap-2 sm:grid-cols-2">{algorithms.map(a=><label key={a} className="border border-border rounded-md p-3 flex gap-2"><input type="checkbox" checked={chosen.includes(a)} onChange={e=>setChosen(c=>e.target.checked?[...c,a]:c.filter(x=>x!==a))}/>{a.replaceAll("_"," ")}</label>)}</div>}
      <div className="rounded-lg border border-border p-3 space-y-2"><h3 className="text-sm font-semibold">Experiment preview</h3><div className="flex flex-wrap gap-2">{(stage==="observation"?encoders.flatMap(e=>decoders.map(d=>e.toUpperCase()+" + "+d.toUpperCase())):chosen).map(v=><span key={v} className="rounded border border-border px-2 py-1 text-xs">{v}</span>)}</div></div>
      <p className="text-xs muted">{count} training jobs + {count} validation jobs · sequential execution</p>
      <button className="control" disabled={busy||count<2||!activeData||(stage==="dynamics"&&!activeObs)||all.some(j=>["queued","running","stopping","unknown"].includes(j.status))} onClick={()=>void submit()}>Run comparison ({count})</button>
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
      <table className="w-full text-xs text-left"><thead><tr>{["Algorithm","Training","Epoch","Validation","Report","Logs"].map(k=><th key={k} className="p-2">{k}</th>)}</tr></thead><tbody>{rows.filter(j=>j.kind!=="benchmark").map(j=>{const b=rows.find(v=>v.depends_on===j.id);const reportId=b?.report_id??b?.id;const stage=b?.config.stage==="observation"?"observation":"dynamics";const href=reportId&&b?.status==="completed"?reportsPath([reportId],stage,activeGroup):"";return <tr key={j.id} className="border-t border-border"><td className="p-2">{j.config.stage==="observation"?`${j.config.encoder?.toUpperCase()} + ${j.config.decoder?.toUpperCase()}`:j.config.algorithm}</td><td>{j.status}</td><td>{j.epoch??0}/{j.max_epochs??"—"}</td><td>{b?.status??"—"}</td><td className="break-all">{href?(<Link className="text-[#5445de] underline-offset-2 hover:underline" to={href}>{reportId}</Link>):"—"}{(j.error||b?.error)&&<p role="alert">{j.error||b?.error}</p>}</td><td className="flex flex-wrap gap-2"><button className="control" onClick={()=>setSelected(j.id)}>Train</button>{b&&<button className="control" onClick={()=>setSelected(b.id)}>Eval</button>}{href&&<Link className="control" to={href}>View Report</Link>}</td></tr>})}</tbody></table>
      <p className="text-xs muted">Opening Benchmark Center preselects all completed validation reports from this comparison (up to 5) under the shared protocol group.</p>
    </section>
    {selected&&<section className="panel p-4"><h3>Job log</h3><pre className="text-xs whitespace-pre-wrap break-all max-h-96 overflow-auto">{log.data?.log??""}</pre></section>}
  </div>
}
