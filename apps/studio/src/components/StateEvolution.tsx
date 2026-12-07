import {useState} from "react"
import {useQuery} from "@tanstack/react-query"
import {LineChart,Line,XAxis,YAxis,Tooltip,ResponsiveContainer,CartesianGrid} from "recharts"

type Point = {day:number;features:Record<string,number>}
type Result = {points:Point[];warning:string}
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
  const [mode,setMode]=useState("direct")
  const [feature,setFeature]=useState("")
  const [result,setResult]=useState<Result|null>(null)
  const [busy,setBusy]=useState(false)
  const [error,setError]=useState("")
  const current=patients.data?.patients.find(p=>p.patient_id===patient)??patients.data?.patients[0]
  const keys=Object.keys(result?.points[0]?.features??{})
  const active=keys.includes(feature)?feature:keys[0]
  const clear=()=>setResult(null)
  async function run(){
    if(!current)return
    setBusy(true);setError("");clear()
    try{
      const grid=[7,15,30,60,90,120,150,180,270,365].filter(d=>d<=days)
      setResult(await api<Result>("/forecast",{run_id:runId,patient_id:current.patient_id,start_index:visit,days:grid,modality,dose_intensity:dose,mode}))
    }catch(e){setError(String(e))}finally{setBusy(false)}
  }
  return <section className="panel p-4 space-y-3">
    <h2 className="font-semibold">Patient State Evolution</h2>
    <p className="text-xs muted">Synthetic test patients only · fixed action · not a causal treatment estimate · {runId}</p>
    <fieldset disabled={busy} className="grid gap-3 md:grid-cols-3">
      <label className="text-xs">Patient<select className="control w-full" value={current?.patient_id??""} onChange={e=>{setPatient(e.target.value);setVisit(0);clear()}}>{patients.data?.patients.map(p=><option key={p.patient_id}>{p.patient_id}</option>)}</select></label>
      <label className="text-xs">Start visit<select className="control w-full" value={visit} onChange={e=>{setVisit(Number(e.target.value));clear()}}>{Array.from({length:current?.visits??0},(_,i)=><option key={i} value={i}>{i+1}</option>)}</select></label>
      <label className="text-xs">Horizon (days)<select className="control w-full" value={days} onChange={e=>{setDays(Number(e.target.value));clear()}}>{[30,90,180,365].map(d=><option key={d}>{d}</option>)}</select></label>
      <label className="text-xs">Fixed action<select className="control w-full" value={modality} onChange={e=>{setModality(e.target.value);clear()}}>{patients.data?.treatments.map(t=><option key={t}>{t}</option>)}</select></label>
      <label className="text-xs">Dose intensity (encoded)<input className="control w-full" type="number" min={0} max={1} step={.1} value={dose} onChange={e=>{setDose(Number(e.target.value));clear()}}/></label>
      <label className="text-xs">Mode<select className="control w-full" value={mode} onChange={e=>{setMode(e.target.value);clear()}}><option value="direct">Direct</option><option value="sequential">Sequential</option></select></label>
    </fieldset>
    <button className="border rounded px-4 py-2 text-sm" disabled={busy||!current||dose<0||dose>1} onClick={()=>void run()}>{busy?"Running…":"Run forecast"}</button>
    {(error||patients.error)&&<p role="alert" className="text-red-500 text-xs">{error||String(patients.error)}</p>}
    {result&&<><label className="text-xs">Clinical feature<select className="control" value={active} onChange={e=>setFeature(e.target.value)}>{keys.map(k=><option key={k}>{k}</option>)}</select></label>
      <ResponsiveContainer width="100%" height={280}><LineChart data={result.points.map(p=>({day:p.day,value:p.features[active]}))}><CartesianGrid vertical={false}/><XAxis dataKey="day" type="number" domain={[0,"dataMax"]}/><YAxis domain={["auto","auto"]}/><Tooltip/><Line dataKey="value" name={active} stroke="#dc2626" dot/></LineChart></ResponsiveContainer>
      <p className="text-xs muted">{result.warning} Lines connect discrete model outputs.</p></>}
  </section>
}
