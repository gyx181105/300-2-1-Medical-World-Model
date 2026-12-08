import { useState } from "react"
import { useQuery } from "@tanstack/react-query"
import { LineChart, Line, XAxis, YAxis, Tooltip, Legend, ResponsiveContainer } from "recharts"

type Run = {id:string; stage:string; architecture:string; out:string; data:string; epochs:number; status:string; started_at:number; error?:string}
type Metrics = {history: Record<string, number>[]; report: Record<string, unknown> | null}
const base="/api/v1/algorithm-jobs/live/training"
async function get<T>(url:string):Promise<T>{
  const r=await fetch(url,{cache:"no-store"})
  if(!r.ok)throw new Error(await r.text())
  return r.json()
}
const fmt=(v?:number)=>typeof v==="number"&&Number.isFinite(v)?v.toPrecision(5):"—"
export default function LiveTraining(){
  const [selected,setSelected]=useState("")
  const runs=useQuery({queryKey:["cli-live"],queryFn:()=>get<{runs:Run[]}>(base),refetchInterval:2000})
  const all=runs.data?.runs??[]
  const active=all.find(r=>r.id===selected)??all.find(r=>r.status==="running")??all[0]
  const metrics=useQuery({queryKey:["cli-live-metrics",active?.id],queryFn:()=>get<Metrics>(base+"/"+active?.id),enabled:!!active,refetchInterval:2000})
  const history=metrics.data?.history??[]
  const last=history.at(-1)
  const keys=["train_loss","val_loss","val_latent_loss","val_clinical_loss","train_time_loss","val_baseline_mse"]
  const colors=["#2563eb","#dc2626","#0d9488","#9333ea","#d97706","#64748b"]
  return <section className="panel p-5 space-y-4">
    <div className="flex flex-wrap justify-between gap-3"><div><h2 className="font-semibold">Live Training · Terminal</h2><p className="text-xs muted">Read-only monitor · automatically follows the latest active CLI run · refresh every 2 seconds</p></div><select className="control" aria-label="Training run" value={selected} onChange={e=>setSelected(e.target.value)}><option value="">Auto-follow</option>{all.map(r=><option key={r.id} value={r.id}>{r.out.split("/").pop()} · {r.status} · {new Date(r.started_at*1000).toLocaleString()}</option>)}</select></div>
    {runs.error||metrics.error?<p role="alert">{String(runs.error||metrics.error)}</p>:null}
    {!active?<p className="text-sm muted">Start train_observation.py or train_dynamics.py in your terminal. Use a new output directory under artifacts.</p>:<>
      <div className="flex flex-wrap gap-3 items-center"><strong>{active.out.split("/").pop()}</strong><span className="text-xs muted">{active.stage} · {active.architecture} · {active.status}</span></div>
      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">{[["Epoch",String(last?.epoch??0)+"/"+active.epochs],["Train loss",fmt(last?.train_loss)],["Validation loss",fmt(last?.val_loss)],["Best validation",history.length?fmt(Math.min(...history.map(h=>h.val_loss))):"—"]].map(([k,v])=><div key={k} className="rounded-lg border border-border p-3"><div className="text-xs muted">{k}</div><div className="text-xl font-semibold tabular-nums">{v}</div></div>)}</div>
      <progress className="w-full h-2" value={last?.epoch??0} max={active.epochs} aria-label="Training epoch progress"/>
      {history.length?<ResponsiveContainer width="100%" height={320}><LineChart data={history}><XAxis dataKey="epoch"/><YAxis/><Tooltip/><Legend/>{keys.map((k,i)=>history.some(h=>typeof h[k]==="number")?<Line key={k} dataKey={k} stroke={colors[i]} dot={false} isAnimationActive={false}/>:null)}</LineChart></ResponsiveContainer>:<p className="text-xs muted">Waiting for the first completed epoch.</p>}
      {active.error&&<p role="alert">{active.error}</p>}
      {metrics.data?.report&&<details open><summary className="text-sm font-semibold">Final evaluation report</summary><pre className="max-h-96 overflow-auto text-xs whitespace-pre-wrap">{JSON.stringify(metrics.data.report,null,2)}</pre></details>}
    </>}
  </section>
}
