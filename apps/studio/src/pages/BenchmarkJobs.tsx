import { useState } from "react"
import { useQuery, useQueryClient } from "@tanstack/react-query"
type Stage="observation"|"dynamics"
type Job={id:string;status:string;config:{stage:Stage;run:string;data:string;split:string;device:string}}
const base="/api/v1/algorithm-jobs"
async function request<T>(path:string,body?:unknown):Promise<T>{
  const res=await fetch(base+path,body===undefined?{cache:"no-store"}:{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)})
  if(!res.ok)throw new Error(await res.text())
  return res.json()
}
export default function BenchmarkJobs(){
  const client=useQueryClient()
  const sources=useQuery({queryKey:["benchmark-sources"],queryFn:()=>request<{runs:{id:string;stage:Stage}[];datasets:string[]}>("/benchmark/sources"),refetchInterval:10000})
  const jobs=useQuery({queryKey:["benchmark-jobs"],queryFn:()=>request<{jobs:Job[]}>("/benchmark/jobs"),refetchInterval:2000})
  const [stage,setStage]=useState<Stage>("dynamics")
  const [run,setRun]=useState("")
  const [data,setData]=useState("")
  const [device,setDevice]=useState("auto")
  const [split,setSplit]=useState("val")
  const [selected,setSelected]=useState("")
  const [busy,setBusy]=useState(false)
  const [error,setError]=useState("")
  const available=(sources.data?.runs??[]).filter(r=>r.stage===stage)
  const activeRun=available.some(r=>r.id===run)?run:available[0]?.id??""
  const datasets=sources.data?.datasets??[]
  const activeData=datasets.includes(data)?data:datasets[0]??""
  const log=useQuery({queryKey:["benchmark-log",selected],queryFn:()=>request<{job:Job;log:string}>("/"+selected+"/log"),enabled:!!selected,refetchInterval:2000})
  async function action(fn:()=>Promise<void>){
    setBusy(true);setError("")
    try{await fn()}catch(e){setError(String(e))}finally{setBusy(false);await client.invalidateQueries({queryKey:["benchmark-jobs"]});await client.invalidateQueries({queryKey:["dynamics-benchmark"]});await client.invalidateQueries({queryKey:["observation-benchmark"]})}
  }
  return <div className="space-y-4">
    <section className="panel p-4 space-y-3"><h2 className="font-semibold">Run Benchmark</h2><p className="text-xs muted">Evaluate existing checkpoints without training. Validation is the default. Test results are research-only, not a locked confirmatory evaluation.</p>
      <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
        <label>Model stage<select className="control w-full" value={stage} onChange={e=>{setStage(e.target.value as Stage);setRun("")}}><option value="dynamics">Dynamics</option><option value="observation">Observation</option></select></label>
        <label>Checkpoint<select className="control w-full" value={activeRun} onChange={e=>setRun(e.target.value)}>{available.map(r=><option key={r.id}>{r.id}</option>)}</select></label>
        <label>Dataset<select className="control w-full" value={activeData} onChange={e=>setData(e.target.value)}>{datasets.map(d=><option key={d}>{d}</option>)}</select></label>
        <label>Split<select className="control w-full" value={split} onChange={e=>setSplit(e.target.value)}><option value="val">Validation</option><option value="test">Test</option></select></label>
        <label>Device<select className="control w-full" value={device} onChange={e=>setDevice(e.target.value)}>{["auto","cpu","mps","cuda"].map(d=><option key={d}>{d}</option>)}</select></label>
      </div>
      <button className="control" disabled={busy||!activeRun||!activeData} onClick={()=>void action(async()=>{const j=await request<Job>("/benchmark/create",{stage,run:activeRun,data:activeData,split,device});setSelected(j.id);await request("/"+j.id+"/start",{})})}>Run Benchmark</button>
      {error&&<p role="alert">{error}</p>}{sources.error&&<p role="alert">{String(sources.error)}</p>}
    </section>
    <section className="panel p-4 overflow-x-auto"><h3 className="font-semibold">Evaluation jobs</h3>{jobs.error&&<p role="alert">{String(jobs.error)}</p>}<table className="w-full text-xs text-left"><thead><tr>{["Checkpoint","Dataset","Split","Status","Actions"].map(k=><th key={k} className="p-2">{k}</th>)}</tr></thead><tbody>{jobs.data?.jobs.map(j=><tr key={j.id} className="border-t border-border"><td className="p-2">{j.config.run}</td><td>{j.config.data}</td><td>{j.config.split}</td><td>{j.status}</td><td className="flex gap-2"><button className="control" onClick={()=>setSelected(j.id)}>Log</button>{j.status==="created"&&<button className="control" disabled={busy} onClick={()=>void action(async()=>{setSelected(j.id);await request("/"+j.id+"/start",{})})}>Start</button>}{j.status==="running"&&<button className="control" disabled={busy} onClick={()=>void action(async()=>{await request("/"+j.id+"/stop",{})})}>Stop</button>}</td></tr>)}</tbody></table></section>
    {selected&&<section className="panel p-4"><h3 className="font-semibold">Evaluation log · {log.data?.job.status??"loading"}</h3><p className="text-xs muted">{selected}</p>{log.error&&<p role="alert">{String(log.error)}</p>}<pre className="text-xs whitespace-pre-wrap break-all max-h-96 overflow-auto">{log.data?.log??""}</pre>{log.data?.job.status==="completed"&&<p>Report available in the corresponding Observation or Dynamics tab.</p>}</section>}
  </div>
}
