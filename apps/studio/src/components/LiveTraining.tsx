import { useState } from "react"
import { useQuery } from "@tanstack/react-query"
import { LineChart, Line, XAxis, YAxis, Tooltip, Legend, ResponsiveContainer, CartesianGrid, ReferenceLine } from "recharts"

type Run = {id:string; stage:string; architecture:string; out:string; data:string; epochs:number; status:string; started_at:number; error?:string}
type Epoch = {epoch:number; best?:boolean; [key:string]:number|boolean|undefined}
type Metrics = {history: Epoch[]; report: Record<string, unknown> | null; config?: Record<string, unknown> | null}
const base="/api/v1/algorithm-jobs/live/training"
async function get<T>(url:string):Promise<T>{
  const r=await fetch(url,{cache:"no-store"})
  if(!r.ok)throw new Error(await r.text())
  return r.json()
}
const fmt=(v:unknown)=>typeof v==="number"&&Number.isFinite(v)?v.toPrecision(5):"—"
export default function LiveTraining(){
  const [selected,setSelected]=useState("")
  const runs=useQuery({queryKey:["cli-live"],queryFn:()=>get<{runs:Run[]}>(base),refetchInterval:2000})
  const all=runs.data?.runs??[]
  const active=all.find(r=>r.id===selected)??all.find(r=>r.status==="running")??all[0]
  const metrics=useQuery({queryKey:["cli-live-metrics",active?.id],queryFn:()=>get<Metrics>(base+"/"+active?.id),enabled:!!active,refetchInterval:2000})
  const history=metrics.data?.history??[]
  const last=history[history.length-1]
  const config=metrics.data?.config
  const numeric=(v:unknown)=>typeof v==="number"&&Number.isFinite(v)?v:undefined
  const cw=numeric(config?.clinical_weight)
  const tw=numeric(config?.time_weight)
  const patience=numeric(config?.patience)
  const best=history.reduce<Epoch|undefined>((prev,h)=>numeric(h.val_loss)!==undefined&&(!prev||Number(h.val_loss)<Number(prev.val_loss))?h:prev,undefined)
  const bestEpoch=numeric(metrics.data?.report?.best_epoch)??best?.epoch
  const stale=last&&bestEpoch!==undefined?last.epoch-bestEpoch:undefined
  const early=active?.status==="completed"&&last&&last.epoch<active.epochs&&patience!==undefined&&stale!==undefined&&stale>=patience
  const dynamics=active?.stage==="dynamics"
  const data=history.map(h=>({...h,gap:numeric(h.val_loss)!==undefined&&numeric(h.train_loss)!==undefined?Number(h.val_loss)-Number(h.train_loss):undefined,configured_lr:numeric(config?.lr)}))
  const terms=[{name:"SUP · State",value:numeric(last?.train_supervised_loss),weight:1,color:"#60a5fa"},{name:"CLI · Clinical",value:numeric(last?.train_clinical_loss),weight:cw,color:"#a78bfa"},{name:"TMP · Temporal",value:numeric(last?.train_time_loss),weight:tw,color:"#f59e0b"}]
  const contributions=terms.map(t=>t.weight===0?0:t.value!==undefined&&t.weight!==undefined?t.value*t.weight:undefined)
  const total=contributions.every(v=>v!==undefined)?contributions.reduce<number>((sum,v)=>sum+(v??0),0):undefined
  const plot=(title:string,description:string,series:{key:string;name:string;color:string;dash?:string}[],empty="No recorded metric")=>{
    const available=series.filter(s=>data.some(h=>typeof (h as Record<string,unknown>)[s.key]==="number"))
    return <div className="rounded-lg border border-border p-4 min-w-0">
      <h3 className="text-sm font-semibold">{title}</h3><p className="text-xs muted mb-3">{description}</p>
      {available.length?<ResponsiveContainer width="100%" height={230}><LineChart data={data} margin={{top:12,right:12,left:0,bottom:4}}><CartesianGrid strokeDasharray="3 3" opacity={0.12}/><XAxis dataKey="epoch" tick={{fontSize:10}}/><YAxis tick={{fontSize:10}} width={65} tickFormatter={v=>fmt(v)}/><Tooltip formatter={v=>fmt(v)} labelFormatter={v=>"Epoch "+v}/><Legend wrapperStyle={{fontSize:11}}/>{bestEpoch!==undefined&&<ReferenceLine x={bestEpoch} stroke="#94a3b8" strokeDasharray="4 4" label={{value:"Best "+bestEpoch,position:"insideTopRight",fontSize:10,fill:"#94a3b8"}}/>}{available.map(s=><Line key={s.key} dataKey={s.key} name={s.name} stroke={s.color} strokeDasharray={s.dash} strokeWidth={1.8} dot={false} isAnimationActive={false}/>)}</LineChart></ResponsiveContainer>:<div className="h-[230px] flex items-center justify-center text-sm muted">{empty}</div>}
    </div>
  }
  return <section className="panel p-5 space-y-4">
    <div className="flex flex-wrap justify-between gap-3"><div><h2 className="font-semibold">Live Training · Terminal</h2><p className="text-xs muted">Read-only monitor · automatically follows the latest active CLI run · refresh every 2 seconds</p></div><select className="control" aria-label="Training run" value={selected} onChange={e=>setSelected(e.target.value)}><option value="">Auto-follow</option>{all.map(r=><option key={r.id} value={r.id}>{r.out.split("/").pop()} · {r.status} · {new Date(r.started_at*1000).toLocaleString()}</option>)}</select></div>
    {runs.error||metrics.error?<p role="alert">{String(runs.error||metrics.error)}</p>:null}
    {!active?<p className="text-sm muted">Start train_observation.py or train_dynamics.py in your terminal. Use a new output directory under artifacts.</p>:<>
      <div className="flex flex-wrap gap-3 items-center"><strong>{active.out.split("/").pop()}</strong><span className="text-xs muted">{active.stage} · {active.architecture} · {active.status}</span></div>
      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">{[["Epoch",String(last?.epoch??0)+"/"+active.epochs],["Train loss",fmt(last?.train_loss)],["Validation loss",fmt(last?.val_loss)],["Best validation",fmt(best?.val_loss)]].map(([k,v])=><div key={k} className="rounded-lg border border-border p-3"><div className="text-xs muted">{k}</div><div className="text-xl font-semibold tabular-nums">{v}</div></div>)}</div>
      <progress className="w-full h-2" value={last?.epoch??0} max={active.epochs} aria-label="Training epoch progress"/>
      <div className="flex flex-wrap gap-x-5 gap-y-2 text-xs muted">
        <span>Best epoch: {bestEpoch??"—"}</span><span>Patience: {stale??"—"}/{patience??"—"}</span><span>Initial LR: {fmt(config?.lr)}</span><span>{early?"Early stopped · best checkpoint restored":active.status==="completed"?"Completed":active.status}</span>
      </div>
      {history.length?<>
        <div className="border-t border-border pt-4"><h2 className="font-semibold">Loss Analysis</h2><p className="text-xs muted">Raw losses and weighted contributions · dashed vertical line marks best validation epoch</p></div>
        {dynamics&&<div className="rounded-lg border border-border p-4 space-y-3">
          <div className="flex justify-between"><h3 className="text-sm font-semibold">Training loss composition</h3><span className="text-xs muted">Epoch {last?.epoch}</span></div>
          <div className="flex h-3 overflow-hidden rounded bg-muted">{total!==undefined&&total>0&&terms.map((t,i)=><div key={t.name} style={{width:((contributions[i]??0)/total*100)+"%",background:t.color}}/>)}</div>
          <div className="grid grid-cols-3 gap-3">{terms.map((t,i)=><div key={t.name} className="min-w-0"><div className="text-xs" style={{color:t.color}}>{t.name}</div><div className="font-semibold tabular-nums">{t.weight===0?"Disabled":fmt(contributions[i])}</div><div className="text-xs muted">Raw {t.weight===0?"—":fmt(t.value)} × {fmt(t.weight)}</div></div>)}</div>
          <p className="text-xs muted">Weighted sum: {fmt(total)} · Recorded total: {fmt(last?.train_loss)}. Contributions are loss values, not gradient shares.</p>
        </div>}
        <div className="grid grid-cols-1 xl:grid-cols-2 gap-3">
          {plot("01 · Convergence","Training and validation objectives",[{key:"train_loss",name:"Train",color:"#60a5fa"},{key:"val_loss",name:"Validation",color:"#f87171"},...(!dynamics?[{key:"val_baseline_mse",name:"Baseline",color:"#94a3b8",dash:"5 4"}]:[])])}
          {dynamics&&plot("02 · Latent prediction","Validation latent rollout vs persistence baseline",[{key:"val_latent_loss",name:"Latent validation",color:"#2dd4bf"},{key:"val_baseline_mse",name:"Persistence",color:"#94a3b8",dash:"5 4"}])}
          {dynamics&&plot("03 · Clinical prediction","Raw clinical losses; validation remains measured when training weight is zero",[{key:"val_clinical_loss",name:"Validation clinical",color:"#a78bfa"},...(cw!==undefined&&cw>0?[{key:"train_clinical_loss",name:"Training clinical",color:"#60a5fa"}]:[])])}
          {dynamics&&plot("04 · Temporal consistency","Training regularization only; independent benchmark measures temporal consistency",tw!==undefined&&tw>0?[{key:"train_time_loss",name:"Temporal train",color:"#f59e0b"}]:[],tw===0?"Not enabled (weight = 0)":"Temporal weight unavailable")}
          {plot("05 · Objective gap","Validation minus training; aggregation may differ, not proof of overfitting",[{key:"gap",name:"Val − Train",color:"#fb7185"}])}
          {plot("06 · Learning rate","Configured initial LR, not measured per-epoch optimizer LR",[{key:"configured_lr",name:"Initial LR (config)",color:"#94a3b8",dash:"5 4"}])}
        </div>
      </>:<p className="text-xs muted">Waiting for the first completed epoch.</p>}
      {active.error&&<p role="alert">{active.error}</p>}
      {metrics.data?.report&&<details open><summary className="text-sm font-semibold">Final evaluation report</summary><pre className="max-h-96 overflow-auto text-xs whitespace-pre-wrap">{JSON.stringify(metrics.data.report,null,2)}</pre></details>}
    </>}
  </section>
}
