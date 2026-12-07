import { useState } from "react"
import { useQuery, useQueryClient } from "@tanstack/react-query"

const base = "/api/v1/algorithm-jobs"
type Job = {id:string; status:string; epoch?:number; max_epochs?:number; config:Record<string,unknown>}
async function request<T>(path:string, body?:unknown):Promise<T> {
  const res = await fetch(base+path, body === undefined ? {cache:"no-store"} : {method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)})
  if (!res.ok) throw new Error(await res.text())
  return res.json() as Promise<T>
}
export default function AlgorithmJobs() {
  const client = useQueryClient()
  const [config,setConfig] = useState({stage:"dynamics",encoder:"gru",decoder:"mlp",mask_ratio:0.2,algorithm:"mlp",gate:"exponential",tau_days:30,step_days:30,time_weight:0,clinical_weight:0,epochs:100,batch_size:32,lr:0.001,patience:15,rollout_steps:3,device:"auto",data:"msp-v01",observation:"mwm-o-v01"})
  const [selected,setSelected] = useState("")
  const [busy,setBusy] = useState(false)
  const [error,setError] = useState("")
  const registry = useQuery({queryKey:["algorithm-registry"],queryFn:()=>request<{algorithms:string[];gates:string[];encoders:string[];decoders:string[]}>("/registry")})
  const jobs = useQuery({queryKey:["algorithm-jobs"],queryFn:()=>request<{jobs:Job[]}>(""),refetchInterval:2000})
  const log = useQuery({queryKey:["algorithm-log",selected],queryFn:()=>request<{job:Job;log:string}>("/"+selected+"/log"),enabled:!!selected,refetchInterval:2000})
  async function action(path:string, body:unknown) {
    setBusy(true);setError("")
    try {
      const job = await request<Job>(path,body)
      setSelected(job.id)
      await client.invalidateQueries({queryKey:["algorithm-jobs"]})
      await client.invalidateQueries({queryKey:["algorithm-log"]})
    } catch(e) {setError(String(e))} finally {setBusy(false)}
  }
  return <section className="panel p-4 space-y-4">
    <h2 className="font-semibold">Create model experiment</h2>
    <p className="text-xs muted">Local single-worker training. One active job at a time. Source IDs refer to directories under artifacts.</p>
    <form className="space-y-3" onSubmit={e=>{e.preventDefault();void action("",config)}}>
      <div className="grid gap-3 md:grid-cols-3">
        <label className="text-xs">Training stage<select className="control w-full" value={config.stage} onChange={e=>setConfig({...config,stage:e.target.value})}><option value="observation">Observation</option><option value="dynamics">Dynamics</option></select></label>
        {config.stage==="observation"&&<>{(["encoder","decoder"] as const).map(k=><label key={k} className="text-xs">{k}<select className="control w-full" value={config[k]} onChange={e=>setConfig({...config,[k]:e.target.value})}>{(k==="encoder"?registry.data?.encoders:registry.data?.decoders)?.map(v=><option key={v}>{v}</option>)}</select></label>)}<label className="text-xs">Mask ratio<input required type="number" min={0.001} max={0.999} step="any" className="control w-full" value={config.mask_ratio} onChange={e=>setConfig({...config,mask_ratio:Number(e.target.value)})}/></label></>}
        {config.stage==="dynamics"&&<label className="text-xs">Algorithm<select className="control w-full" value={config.algorithm} onChange={e=>setConfig({...config,algorithm:e.target.value})}>{registry.data?.algorithms.map(v=><option key={v}>{v}</option>)}</select></label>}
        {config.stage==="dynamics"&&config.algorithm==="time_gated_residual"&&<label className="text-xs">Time gate<select className="control w-full" value={config.gate} onChange={e=>setConfig({...config,gate:e.target.value})}>{registry.data?.gates.map(v=><option key={v}>{v}</option>)}</select></label>}
        <label className="text-xs">Device<select className="control w-full" value={config.device} onChange={e=>setConfig({...config,device:e.target.value})}>{["auto","cpu","mps","cuda"].map(v=><option key={v}>{v}</option>)}</select></label>
        {(["data","observation"] as const).filter(k=>k==="data"||config.stage==="dynamics").map(k=><label key={k} className="text-xs">{k}<input required className="control w-full" value={config[k]} onChange={e=>setConfig({...config,[k]:e.target.value})}/></label>)}
        {(["epochs","batch_size","lr","patience","rollout_steps","tau_days"] as const).filter(k=>(k!=="rollout_steps"||config.stage==="dynamics")&&(k!=="tau_days"||(config.stage==="dynamics"&&config.algorithm==="time_gated_residual"))).map(k=><label key={k} className="text-xs">{k}<input required type="number" min={k==="lr"?0.00000001:1} step={k==="lr"||k==="tau_days"?"any":1} className="control w-full" value={config[k]} onChange={e=>setConfig({...config,[k]:Number(e.target.value)})}/></label>)}
        {config.stage==="dynamics"&&config.algorithm==="neural_ode"&&<label className="text-xs">RK4 maximum step (days)<input required type="number" min={0.01} max={3650} step="any" className="control w-full" value={config.step_days} onChange={e=>setConfig({...config,step_days:Number(e.target.value)})}/></label>}
        {config.stage==="dynamics"&&<><label className="text-xs">Time consistency weight (λ)<input required type="number" min={0} step="any" className="control w-full" value={config.time_weight} onChange={e=>setConfig({...config,time_weight:Number(e.target.value)})}/><span className="muted">0 = disabled; try 0.01, 0.1, 1</span></label>
        <label className="text-xs">Clinical prediction weight (λ)<input required type="number" min={0} step="any" className="control w-full" value={config.clinical_weight} onChange={e=>setConfig({...config,clinical_weight:Number(e.target.value)})}/><span className="muted">0 = disabled</span></label></>}
      </div>
      <button disabled={busy||!registry.data} className="border rounded px-4 py-2 text-sm" type="submit">Create experiment</button>
    </form>
    {(error||registry.error||jobs.error||log.error)&&<p role="alert" className="text-sm text-red-500 break-all">{error||String(registry.error||jobs.error||log.error)}</p>}
    <div className="overflow-x-auto"><table className="w-full text-xs text-left"><thead><tr><th>Experiment</th><th>Status</th><th>Epoch progress</th><th>Algorithm</th><th>Time λ</th><th>Clinical λ</th><th>Actions</th></tr></thead><tbody>{jobs.data?.jobs.map(j=><tr key={j.id} className="border-t border-border"><td className="py-2"><button className="underline" onClick={()=>setSelected(j.id)}>{j.id}</button></td><td>{j.status}</td><td className="min-w-32"><progress className="w-24 accent-red-600" value={j.epoch??0} max={j.max_epochs??1}/><span className="ml-2">{j.epoch??0}/{j.max_epochs??"—"}</span></td><td>{j.config.stage==="observation"?`${j.config.encoder} / ${j.config.decoder}`:String(j.config.algorithm)}</td><td>{j.config.stage==="observation"?"—":String(j.config.time_weight??0)}</td><td>{j.config.stage==="observation"?"—":String(j.config.clinical_weight??0)}</td><td>{j.status==="created"&&<button disabled={busy} className="border rounded px-2" onClick={()=>void action("/"+j.id+"/start",{})}>Start</button>}{j.status==="running"&&<button disabled={busy} className="border rounded px-2" onClick={()=>void action("/"+j.id+"/stop",{})}>Stop</button>}</td></tr>)}</tbody></table></div>
    {selected&&<div><h3 className="text-xs font-semibold mb-2">Live log · {selected}</h3><pre className="max-h-80 overflow-auto whitespace-pre-wrap text-xs bg-muted p-3">{log.data?.log||"No output yet"}</pre></div>}
  </section>
}
