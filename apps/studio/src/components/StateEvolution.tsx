import {useState} from "react"
import {useQuery} from "@tanstack/react-query"
import {LineChart,Line,XAxis,YAxis,Tooltip,ResponsiveContainer,CartesianGrid,Legend,ReferenceLine} from "recharts"

type Point = {day:number;features:Record<string,number>}
type Observed = {day:number;features:Record<string,number|null>}
type Result = {points:Point[];warning:string;history?:Observed[];actual?:Observed[];persistence?:Observed[];one_step?:Point[];reconstruction?:Point[];metrics?:Record<string,{count:number;mae:number|null;rmse:number|null;bias:number|null;baseline_mae?:number|null;baseline_count?:number;mae_improvement?:number|null;initial_bias?:number|null;one_step_mae?:number|null;one_step_rmse?:number|null;reconstruction_mae?:number|null;reconstruction_rmse?:number|null}>}
async function api<T>(path:string,body?:unknown):Promise<T>{
  const res=await fetch("/api/v1/state-evolution"+path,body===undefined?{cache:"no-store"}:{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)})
  if(!res.ok)throw new Error(await res.text())
  return res.json() as Promise<T>
}
export default function StateEvolution({runId}:{runId:string}){
  const patients=useQuery({queryKey:["evolution-patients",runId],queryFn:()=>api<{patients:{patient_id:string;visits:number}[];treatments:string[]}>("/patients?run_id="+encodeURIComponent(runId))})
  const [patient,setPatient]=useState("")
  const [visit,setVisit]=useState(0)
  const [days,setDays]=useState(180)
  const [modality,setModality]=useState("none")
  const [dose,setDose]=useState(0)
  const [replay,setReplay]=useState(true)
  const [mode,setMode]=useState("direct")
  const [feature,setFeature]=useState("")
  const [result,setResult]=useState<Result|null>(null)
  const [busy,setBusy]=useState(false)
  const [error,setError]=useState("")
  const current=patients.data?.patients.find(p=>p.patient_id===patient)??patients.data?.patients[0]
  const keys=Object.keys(result?.points[0]?.features??{})
  const active=keys.includes(feature)?feature:keys[0]
  const chart = [...new Set([...(result?.history??[]),...(result?.actual??[]),...(result?.points??[])].map(p=>p.day))].sort((a,b)=>a-b).map(day=>({day,oneStep:result?.one_step?.find(p=>p.day===day)?.features[active],reconstruction:result?.reconstruction?.find(p=>p.day===day)?.features[active],persistence:result?.persistence?.find(p=>p.day===day)?.features[active]??(day===0?result?.history?.find(p=>p.day===0)?.features[active]:null),prediction:result?.points.find(p=>p.day===day)?.features[active],history:result?.history?.find(p=>p.day===day)?.features[active],actual:result?.actual?.find(p=>p.day===day)?.features[active]??(day===0?result?.history?.find(p=>p.day===0)?.features[active]:null)}))
  const metric=result?.metrics?.[active]
  const clear=()=>setResult(null)
  async function run(){
    if(!current)return
    setBusy(true);setError("");clear()
    try{
      const grid=[7,15,30,60,90,120,150,180,270,365].filter(d=>d<=days)
      if(replay){setResult(await api<Result>("/replay",{run_id:runId,patient_id:current.patient_id,start_index:visit,horizon_days:days}));return}
      setResult(await api<Result>("/forecast",{run_id:runId,patient_id:current.patient_id,start_index:visit,days:grid,modality,dose_intensity:dose,mode}))
    }catch(e){setError(String(e))}finally{setBusy(false)}
  }
  return <section className="panel p-4 space-y-3">
    <h2 className="font-semibold">Patient State Evolution</h2>
    <p className="text-xs muted">Synthetic test patients only · retrospective replay or hypothetical simulation · {runId}</p>
    <label className="text-xs">Research mode <select disabled={busy} className="control" value={replay?"replay":"simulation"} onChange={e=>{setReplay(e.target.value==="replay");clear()}}><option value="replay">Replay · recorded actions</option><option value="simulation">Simulation · fixed action</option></select></label>
    <fieldset disabled={busy} className="grid gap-3 md:grid-cols-3">
      <label className="text-xs">Patient<select className="control w-full" value={current?.patient_id??""} onChange={e=>{setPatient(e.target.value);setVisit(0);clear()}}>{patients.data?.patients.map(p=><option key={p.patient_id}>{p.patient_id}</option>)}</select></label>
      <label className="text-xs">Start visit<select className="control w-full" value={visit} onChange={e=>{setVisit(Number(e.target.value));clear()}}>{Array.from({length:current?.visits??0},(_,i)=><option key={i} value={i}>{i+1}</option>)}</select></label>
      <label className="text-xs">Horizon (days)<select className="control w-full" value={days} onChange={e=>{setDays(Number(e.target.value));clear()}}>{[30,90,180,365].map(d=><option key={d}>{d}</option>)}</select></label>
      {!replay&&<><label className="text-xs">Fixed action<select className="control w-full" value={modality} onChange={e=>{setModality(e.target.value);clear()}}>{patients.data?.treatments.map(t=><option key={t}>{t}</option>)}</select></label>
      <label className="text-xs">Dose intensity (encoded)<input className="control w-full" type="number" min={0} max={1} step={.1} value={dose} onChange={e=>{setDose(Number(e.target.value));clear()}}/></label>
      <label className="text-xs">Mode<select className="control w-full" value={mode} onChange={e=>{setMode(e.target.value);clear()}}><option value="direct">Direct</option><option value="sequential">Sequential</option></select></label></>}
    </fieldset>
    <button className="border rounded px-4 py-2 text-sm" disabled={busy||!current||dose<0||dose>1} onClick={()=>void run()}>{busy?"Running…":"Run forecast"}</button>
    {(error||patients.error)&&<p role="alert" className="text-red-500 text-xs">{error||String(patients.error)}</p>}
    {result&&<><label className="text-xs">Clinical feature<select className="control" value={active} onChange={e=>setFeature(e.target.value)}>{keys.map(k=><option key={k}>{k}</option>)}</select></label>
      {metric&&<div className="grid grid-cols-4 gap-2 text-sm">{Object.entries(metric).map(([k,v])=><div key={k} className="border rounded p-2"><div className="muted text-xs">{k.toUpperCase()}</div>{v==null?"—":k==="mae_improvement"?`${(100*v).toFixed(2)}%`:v.toFixed(k.endsWith("count")?0:3)}</div>)}</div>}
      <ResponsiveContainer width="100%" height={300}><LineChart data={chart}><CartesianGrid vertical={false}/><XAxis dataKey="day" type="number" domain={["dataMin","dataMax"]}/><YAxis domain={["auto","auto"]}/><Tooltip/><Legend/><ReferenceLine x={0} stroke="#64748b" strokeDasharray="4 4"/><Line dataKey="prediction" name="Rollout prediction" stroke="#dc2626" dot connectNulls={false}/>{result.history&&<Line dataKey="history" name="Historical observation" stroke="#94a3b8" dot connectNulls={false}/>}{result.actual&&<Line dataKey="actual" name="Recorded follow-up" stroke="#16a34a" strokeDasharray="4 3" dot connectNulls={false}/>}{result.persistence&&<Line dataKey="persistence" name="Persistence baseline" stroke="#d97706" strokeDasharray="3 3" dot={false}/>}{result.one_step&&<Line dataKey="oneStep" name="One-step forecast" stroke="#60a5fa" dot connectNulls={false}/>}{result.reconstruction&&<Line dataKey="reconstruction" name="Reconstruction (not forecast)" stroke="#a78bfa" strokeDasharray="5 3" dot connectNulls={false}/>}</LineChart></ResponsiveContainer>
      {result.one_step&&<p className="text-xs muted">Diagnostics: one-step uses observations strictly before each target; reconstruction sees the target visit. Compare MAE on the same observed targets; errors are not additive.</p>}
      {result.actual&&<div className="overflow-x-auto"><table className="w-full text-xs"><thead><tr>{["Day","Prediction","Observed","Error","Absolute error"].map(k=><th key={k} className="text-left p-2">{k}</th>)}</tr></thead><tbody>{result.actual.map((a,i)=>{const p=result.points[i+1]?.features[active],v=a.features[active],e=v==null||p==null?null:p-v;return <tr key={i}>{[a.day,p,v,e,e==null?null:Math.abs(e)].map((x,j)=><td key={j} className="p-2">{x==null?"—":x.toFixed(j===0?0:3)}</td>)}</tr>})}</tbody></table></div>}
      <p className="text-xs muted">{result.warning} Lines connect discrete model outputs.</p></>}
  </section>
}
