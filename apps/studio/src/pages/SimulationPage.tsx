import { useEffect, useMemo, useState } from "react"
import { useQuery, useMutation } from "@tanstack/react-query"
import { ComposedChart, Area, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ReferenceLine, ResponsiveContainer } from "recharts"
import { Button } from "@/components/ui/button"
import humanImage from "../../../front/public/world-model/digital-human-fullbody.png"

type Visit = { index: number; day: number; features: Record<string, number | null>; treatments: string[] }
type Forecast = { calibrated?: boolean | null; interval_method?: "gaussian" | "conformal" | null; coverage_warning?: string | null; model_version?:string; prediction_mode?:string; patient_id: string; mode: string; start_day: number; history: Visit[]; actual: Visit[]; initial_latent: number[]; predictions: { step: number; day: number; features: Record<string, number>; latent: number[]; intervals?: Record<string, Record<string, {lower:number;upper:number}>> }[]; warning: string }
type Status = { models: {id:string;label:string;calibration_available?:boolean;calibration_id?:string|null}[]; ready: boolean; treatments: string[]; max_horizon: number }
const base = "/api/v1/simulation"
async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(base + path, { cache: "no-store", ...init })
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    throw new Error(typeof body?.detail === "string" ? body.detail : "API " + response.status)
  }
  return response.json() as Promise<T>
}
const units: Record<string,string> = { afp:"ng/mL", alt:"U/L", ast:"U/L", tbil:"μmol/L", albumin:"g/L", inr:"", platelet:"×10⁹/L", creatinine:"mg/dL", tumor_size_cm:"cm", tumor_number:"count" }
const fmt = (v: number | null | undefined) => v == null ? "—" : v.toLocaleString(undefined,{maximumFractionDigits: 3})
// Local PCA over the displayed trajectories, using a shared centered Gram matrix.
// Jacobi eigensolver is inexpensive here: only a few forecast frames per scenario.
function projectStates(rows:number[][]) {
  const n=rows.length,d=rows[0]?.length??0
  if(n<2||!d||rows.some(r=>r.length!==d||r.some(v=>!Number.isFinite(v)))) return null
  const mean=Array.from({length:d},(_,j)=>rows.reduce((a,r)=>a+r[j],0)/n)
  const centered=rows.map(r=>r.map((v,j)=>v-mean[j]))
  const gram=centered.map(a=>centered.map(b=>a.reduce((sum,v,j)=>sum+v*b[j],0)))
  const vectors:number[][]=Array.from({length:n},(_,i)=>Array.from({length:n},(_,j)=>i===j?1:0))
  for(let iter=0;iter<100*n*n;iter++){
    let p=0,q=1
    for(let i=0;i<n;i++)for(let j=i+1;j<n;j++)if(Math.abs(gram[i][j])>Math.abs(gram[p][q])){p=i;q=j}
    if(Math.abs(gram[p][q])<=1e-12*Math.max(1,...gram.map((r,i)=>Math.abs(r[i]))))break
    const angle=.5*Math.atan2(2*gram[p][q],gram[q][q]-gram[p][p]),c=Math.cos(angle),s=Math.sin(angle)
    const pp=gram[p][p],qq=gram[q][q],pq=gram[p][q]
    for(let k=0;k<n;k++)if(k!==p&&k!==q){const a=gram[k][p],b=gram[k][q];gram[k][p]=gram[p][k]=c*a-s*b;gram[k][q]=gram[q][k]=s*a+c*b}
    gram[p][p]=c*c*pp-2*s*c*pq+s*s*qq;gram[q][q]=s*s*pp+2*s*c*pq+c*c*qq;gram[p][q]=gram[q][p]=0
    for(let k=0;k<n;k++){const a=vectors[k][p],b=vectors[k][q];vectors[k][p]=c*a-s*b;vectors[k][q]=s*a+c*b}
  }
  const order=Array.from({length:n},(_,i)=>i).sort((a,b)=>gram[b][b]-gram[a][a])
  const eigen=order.map(i=>Math.max(0,gram[i][i])),total=eigen.reduce((a,b)=>a+b,0)
  if(total<=1e-12)return null
  return {points:rows.map((_,i)=>({x:vectors[i][order[0]]*Math.sqrt(eigen[0]),y:vectors[i][order[1]]*Math.sqrt(eigen[1])})),variance:[eigen[0]/total,eigen[1]/total]}
}
function StateSpace({paths,frame,onFrame}:{paths:{name:string;states:number[][]}[];frame:number;onFrame:(i:number)=>void}){
  // Fit once per result set, never per playback frame.
  const projection=useMemo(()=>projectStates(paths.flatMap(p=>p.states)),[paths])
  if(!projection)return <section className="panel p-5 text-sm muted">当前隐状态不足以形成有效二维 PCA 投影。</section>
  const pts=projection.points
  const minX=Math.min(...pts.map(p=>p.x)),maxX=Math.max(...pts.map(p=>p.x)),minY=Math.min(...pts.map(p=>p.y)),maxY=Math.max(...pts.map(p=>p.y))
  const scale=Math.min(510/Math.max(maxX-minX,1e-9),230/Math.max(maxY-minY,1e-9))
  const x=(v:number)=>300+(v-(minX+maxX)/2)*scale,y=(v:number)=>150-(v-(minY+maxY)/2)*scale
  let offset=0
  const groups=paths.map(p=>{const points=pts.slice(offset,offset+p.states.length);offset+=p.states.length;return {...p,points}})
  return <section className="panel p-5"><div className="flex flex-wrap justify-between gap-3"><div><p className="text-xs muted tracking-widest">PATIENT STATE SPACE / PCA</p><h2 className="text-lg font-semibold mt-1">二维患者状态空间</h2></div><span className="text-xs muted">二维解释方差 {((projection.variance[0]+projection.variance[1])*100).toFixed(1)}%</span></div>
  <svg viewBox="0 0 600 320" className="w-full max-h-[420px] mt-4" role="img" aria-label="真实隐状态 PCA 轨迹">
  {[40,100,160,220,280].map(v=><line key={v} x1="35" x2="565" y1={v} y2={v} stroke="#888" strokeOpacity=".13"/>)}{[50,150,250,350,450,550].map(v=><line key={v} x1={v} x2={v} y1="25" y2="285" stroke="#888" strokeOpacity=".13"/>)}
  {groups.map((g,i)=><g key={i}><polyline points={g.points.map(p=>x(p.x)+","+y(p.y)).join(" ")} fill="none" stroke={i===0?"#d12436":i===1?"#777":"#aaa"} strokeWidth={i===0?2.5:1.8} strokeDasharray={i===0?undefined:i===1?"6 4":"2 4"}/>{g.points.map((p,j)=><g key={j}><circle cx={x(p.x)} cy={y(p.y)} r={j===frame?6:3} fill={i===0?"#d12436":"#888"} opacity={j===frame?1:.6}><title>{g.name} · T+{j} · PC1 {p.x.toFixed(3)} · PC2 {p.y.toFixed(3)}</title></circle>{i===0&&<text x={x(p.x)+8} y={y(p.y)-8} fontSize="10" fill="currentColor">{j===0?"当前":"T+"+j}</text>}</g>)}</g>)}
  <text x="565" y="310" textAnchor="end" fontSize="11" fill="#888">PC1 · {(projection.variance[0]*100).toFixed(1)}%</text><text x="35" y="15" fontSize="11" fill="#888">PC2 · {(projection.variance[1]*100).toFixed(1)}%</text></svg>
  <div className="flex flex-wrap gap-4 text-xs muted">{groups.map((g,i)=><span key={i}><span style={{color:i===0?"#d12436":"#888"}}>● </span>{g.name}</span>)}</div>
  <div className="flex flex-wrap gap-2 mt-4">{paths[0].states.map((_,i)=><button key={i} onClick={()=>onFrame(i)} aria-pressed={frame===i} className="rounded border px-3 py-1 text-xs" style={{borderColor:frame===i?"#d12436":undefined}}>{i===0?"当前":"T+"+i}</button>)}</div>
  <p className="text-xs muted mt-3">仅对本次展示的真实隐状态联合拟合 PCA；不同请求的坐标不可直接比较。二维投影可能丢失信息，方向与距离不代表临床风险或疗效。</p></section>
}
export default function SimulationPage() {
  const [selectedModel,setSelectedModel] = useState("")
  const [patient,setPatient] = useState("")
  const [start,setStart] = useState(0)
  const [mode,setMode] = useState<"replay"|"simulation">("simulation")
  const [horizon,setHorizon] = useState(3)
  const [interval,setInterval] = useState(30)
  const [modality,setModality] = useState("none")
  const [dose,setDose] = useState(1)
  const [method,setMethod] = useState<"gaussian"|"conformal">("gaussian")
  const [level,setLevel] = useState("all")
  const [compare,setCompare] = useState(false)
  const [feature,setFeature] = useState("afp")
  const [frame,setFrame] = useState(0)
  const [playing,setPlaying] = useState(false)
  const [speed,setSpeed] = useState(1000)
  const [technical,setTechnical] = useState(false)
  const [scenarioCompare,setScenarioCompare] = useState(false)
  const status = useQuery({queryKey:["sim-status"],queryFn:()=>request<Status>("/status"),refetchInterval:5000})
  const models = status.data?.models ?? []
  const modelId = models.some(m=>m.id===selectedModel) ? selectedModel : (models.find(m=>m.id.startsWith("d:") && m.id.includes("mwm-v1-candidate-01"))?.id ?? models.find(m=>m.id.startsWith("d:"))?.id ?? models.find(m=>m.id==="mwm-u-v01")?.id ?? models.find(m=>m.id==="mwm-j-v01")?.id ?? models.find(m=>m.id==="mwm-p-v02")?.id ?? models[0]?.id ?? "")
  const selected = models.find(m=>m.id===modelId)
  const available = selected?.calibration_available === true
  const intervalMethod = available ? method : "gaussian"
  const query = "?model_id="+encodeURIComponent(modelId)
  const patients = useQuery({queryKey:["sim-patients",modelId],queryFn:()=>request<{patients:{patient_id:string;visits:number}[]}>("/patients"+query),enabled:!!modelId && status.data?.ready===true})
  const id = patient || patients.data?.patients[0]?.patient_id || ""
  const detail = useQuery({queryKey:["sim-patient",modelId,id],queryFn:()=>request<{visits:Visit[]}>("/patients/"+encodeURIComponent(id)+query),enabled:!!modelId && !!id && status.data?.ready===true})
  const visits = detail.data?.visits ?? []
  const max = Math.max(0,Math.min(5,status.data?.max_horizon??5,mode==="replay"?visits.length-start-1:5))
  const steps = Math.min(horizon,max)
  const mutation = useMutation({mutationFn:async()=>{
    const payload = {model_id:modelId,patient_id:id,start_index:start,mode,horizon:steps,interval_days:interval,modality,dose_intensity:dose}
    const forecast = (method: "gaussian"|"conformal") => request<Forecast>("/forecast",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({...payload,interval_method:method})})
    const primary = await forecast(intervalMethod)
    const scenarios = mode==="simulation" && scenarioCompare ? await Promise.all(status.data!.treatments.filter(t=>t!==modality && ["none","tace","systemic"].includes(t)).slice(0,2).map(async t=>({modality:t,result:await request<Forecast>("/forecast",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({...payload,modality:t,dose_intensity:t==="none"?0:1,interval_method:intervalMethod})})}))) : []
    const alternate = compare && available ? await forecast(intervalMethod==="gaussian"?"conformal":"gaussian") : null
    return {primary,alternate,scenarios,payload}
  }})
  const result = mutation.data?.primary
  const alternate = mutation.data?.alternate
  const pointsEqual = alternate && result ? JSON.stringify(result.predictions.map(p=>[p.day,p.features,p.latent])) === JSON.stringify(alternate.predictions.map(p=>[p.day,p.features,p.latent])) && JSON.stringify(result.initial_latent) === JSON.stringify(alternate.initial_latent) : null
  const error = status.error || patients.error || detail.error || mutation.error
  const levels = ["95", "90", "80"] as const
  const hasIntervals = result?.predictions.some(p=>p.intervals?.["90"]?.[feature]) ?? false
  const bands = (v: Forecast["predictions"][number]) => Object.fromEntries(levels.map(l=>{
    const b = v.intervals?.[l]?.[feature]
    return ["band"+l, b ? [b.lower,b.upper] : null]
  }))
  const chart = result ? [...result.history.map(v=>({day:v.day,history:v.features[feature],actual:v.day===result.start_day?v.features[feature]:null,prediction:v.day===result.start_day?v.features[feature]:null,...Object.fromEntries(levels.map(l=>["band"+l,hasIntervals && v.day===result.start_day && v.features[feature]!=null ? [v.features[feature],v.features[feature]] : null]))})),...result.predictions.map(v=>({day:v.day,history:null,actual:result.actual.find(a=>a.day===v.day)?.features[feature]??null,prediction:v.features[feature], ...bands(v),alternateBand:(()=>{const b=alternate?.predictions.find(p=>p.step===v.step)?.intervals?.[level==="all"?"90":level]?.[feature];return b?[b.lower,b.upper]:null})()}))] : []
  const scenarios = mutation.data?.scenarios ?? []
  const activeFrame = Math.min(frame,result?.predictions.length ?? 0)
  const activeState = activeFrame===0 ? result?.history.at(-1)?.features : result?.predictions[activeFrame-1]?.features
  const labels: Record<string,string> = {afp:"甲胎蛋白",alt:"谷丙转氨酶",ast:"谷草转氨酶",tbil:"总胆红素",albumin:"白蛋白",inr:"INR",platelet:"血小板",creatinine:"肌酐",tumor_size_cm:"肿瘤直径",tumor_number:"肿瘤数量"}
  const latent = result ? [result.initial_latent,...result.predictions.map(p=>p.latent)] : []
  const statePaths = useMemo(()=>result?[{name:result.mode==="replay"?"历史回放":"选定情景",states:[result.initial_latent,...result.predictions.map(p=>p.latent)]},...(mutation.data?.scenarios??[]).map(q=>({name:q.modality,states:[q.result.initial_latent,...q.result.predictions.map(p=>p.latent)]}))]:[],[result,mutation.data])
  const scale = Math.max(0.000001,...latent.flat().map(Math.abs))
  const frameCount = result?.predictions.length ?? 0
  useEffect(()=>{
    if (!result || !playing || frame >= frameCount) return
    const timer = window.setTimeout(()=>setFrame(f=>Math.min(f+1,frameCount)),speed)
    return ()=>window.clearTimeout(timer)
  },[result,playing,frame,frameCount,speed])
  useEffect(()=>{if (!result || frame>=frameCount) setPlaying(false)},[result,frame,frameCount])
  const activeDay = activeFrame===0 ? result?.start_day : result?.predictions[activeFrame-1]?.day
  const distance = (a:number[],b:number[])=>Math.hypot(...a.map((v,i)=>v-(b[i]??0)))
  const distances = latent.map(v=>distance(v,latent[0]))
  const maxDistance = Math.max(1e-9,...distances)
  const increments = latent.map((v,i)=>i===0?0:distance(v,latent[i-1]))
  const maxIncrement = Math.max(1e-9,...increments)
  const exportReport = ()=>{
    if(!result||!mutation.data)return
    const run=mutation.data.payload
    const report={schema_version:"1.0",research_only:true,generated_at:new Date().toISOString(),request:run,model_version:result.model_version??null,patient_id:result.patient_id,forecast:result,scenario_results:scenarios,alternate_interval_result:alternate??null,latent_distance_from_initial:distances,latent_step_distance:increments,notice:"合成数据研究用途；非临床诊疗建议，情景差异不代表因果疗效。"}
    const url=URL.createObjectURL(new Blob([JSON.stringify(report,null,2)],{type:"application/json"}))
    const link=document.createElement("a");link.href=url;link.download="mwm-simulation-"+result.patient_id.replace(/[^a-zA-Z0-9_-]/g,"_")+".json";document.body.appendChild(link);link.click();link.remove();window.setTimeout(()=>URL.revokeObjectURL(url),1000)
  }
  return <div className="space-y-5">
    <header><h1 className="text-2xl font-semibold tracking-tight">患者数字孪生 · Digital Twin</h1><p className="text-xs muted mt-1">模型驱动的肝癌病程推演 · 合成验证数据 · Research only</p></header>
    {error && <div role="alert" className="panel p-4 text-sm text-red-500">{String(error)}。请检查 Studio 后端及模型产物。</div>}
    {!status.data?.ready && <section className="panel p-5 text-sm muted">{status.isPending?"正在检查模型状态…":"模型尚未就绪，请确认 Simulation API、best.pt、evaluation.json 和数据集。"} <Button variant="outline" onClick={()=>void status.refetch()}>Refresh</Button></section>}
    {status.data?.ready && <section className="panel p-5 space-y-4">
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <label className="grid gap-1 text-xs muted">推演模型<select className="control" value={modelId} disabled={mutation.isPending} onChange={e=>{setSelectedModel(e.target.value);setMethod("gaussian");setPatient("");setStart(0);mutation.reset()}}>{models.map(m=><option key={m.id} value={m.id}>{m.label}</option>)}</select></label>
        <label className="grid gap-1 text-xs muted">选择患者<select className="control" value={id} disabled={mutation.isPending} onChange={e=>{setPatient(e.target.value);setStart(0);mutation.reset()}}>{(patients.data?.patients??[]).map(p=><option key={p.patient_id}>{p.patient_id}</option>)}</select></label>
        <label className="grid gap-1 text-xs muted">预测起点<select className="control" value={start} disabled={mutation.isPending} onChange={e=>{setStart(Number(e.target.value));mutation.reset()}}>{visits.map(v=><option key={v.index} value={v.index}>Visit {v.index+1} · Day {v.day}</option>)}</select></label>
        <label className="grid gap-1 text-xs muted">推演方式<select className="control" value={mode} disabled={mutation.isPending} onChange={e=>{setMode(e.target.value as typeof mode);mutation.reset()}}><option value="replay">历史回放</option><option value="simulation">情景推演</option></select></label>
        <label className="grid gap-1 text-xs muted">预测窗口<select className="control" value={steps} disabled={mutation.isPending} onChange={e=>{setHorizon(Number(e.target.value));mutation.reset()}}>{max===0&&<option value={0}>无后续访视</option>}{Array.from({length:max},(_,i)=><option key={i} value={i+1}>{mode==="simulation"?((i+1)*interval)+" 天":(i+1)+" 次访视"}</option>)}</select></label>
        <label className="grid gap-1 text-xs muted">Interval Method<select className="control" value={intervalMethod} disabled={mutation.isPending||!available} onChange={e=>{setMethod(e.target.value as typeof method);mutation.reset()}}><option value="gaussian">Gaussian · Original</option>{available&&<option value="conformal">Conformal · Calibrated</option>}</select><span className="text-xs muted">{available?selected?.calibration_id:"No matching calibration artifact"}</span></label>
        {mode==="simulation"&&<><label className="grid gap-1 text-xs muted">时间间隔<select className="control" value={interval} disabled={mutation.isPending} onChange={e=>{setInterval(Number(e.target.value));mutation.reset()}}>{[30,60,90,120].map(d=><option key={d} value={d}>{d} 天</option>)}</select></label><label className="grid gap-1 text-xs muted">治疗条件<select className="control" value={modality} disabled={mutation.isPending} onChange={e=>{setModality(e.target.value);mutation.reset()}}>{status.data.treatments.map(t=><option key={t}>{t}</option>)}</select></label><label className="grid gap-1 text-xs muted">相对干预强度 · {dose.toFixed(1)}<input type="range" min={0} max={1} step={0.1} value={dose} disabled={mutation.isPending||modality==="none"} onChange={e=>{setDose(Number(e.target.value));mutation.reset()}}/></label></>}
      </div>
      {mode==="simulation" && <label className="flex items-center gap-2 text-xs muted"><input type="checkbox" checked={scenarioCompare} disabled={mutation.isPending} onChange={e=>{setScenarioCompare(e.target.checked);mutation.reset()}}/>比较其他固定治疗条件（额外模型推理）</label>}
      {available && <label className="flex items-center gap-2 text-xs muted"><input type="checkbox" checked={compare} disabled={mutation.isPending} onChange={e=>{setCompare(e.target.checked);mutation.reset()}}/>Compare Gaussian / Conformal on shared axis</label>}
      <div className="flex flex-wrap items-center justify-between gap-3"><p className="text-xs muted">{mode==="replay"?"使用历史实际治疗与时间间隔进行回顾性预测。":"固定假设治疗条件，不代表因果治疗效果。"}</p><Button disabled={!modelId||!id||!visits.length||steps===0||mutation.isPending} onClick={()=>{setPlaying(false);setFrame(0);mutation.mutate()}}>{mutation.isPending?"推演中…":"运行推演"}</Button></div>
    </section>}
    {result && <><section className="panel p-5">
      <div className="flex flex-wrap items-center justify-between gap-3"><div><p className="text-xs muted tracking-widest">DIGITAL PATIENT / {result.patient_id}</p><h2 className="text-xl font-semibold mt-1">患者状态演化</h2></div><span className="text-xs muted">Day {activeFrame===0?result.start_day:result.predictions[activeFrame-1]?.day} · {activeFrame===0?"历史观测":"模型预测"}</span></div>
      <div className="mt-4 flex flex-wrap items-center gap-2 border-y py-3">
        <Button size="sm" onClick={()=>{if(playing){setPlaying(false)}else{if(frame>=frameCount)setFrame(0);setPlaying(true)}}} disabled={!frameCount}>{playing?"暂停":"▶ 播放推演"}</Button>
        <Button size="sm" variant="outline" onClick={()=>{setPlaying(false);setFrame(0)}}>重置</Button>
        <select className="control" aria-label="播放速度" value={speed} onChange={e=>setSpeed(Number(e.target.value))}><option value={1600}>慢速</option><option value={1000}>正常</option><option value={500}>快速</option></select>
        <input aria-label="推演进度" type="range" min={0} max={frameCount} step={1} value={activeFrame} onChange={e=>{setPlaying(false);setFrame(Number(e.target.value))}} className="min-w-24 flex-1 accent-red-600"/>
        <span className="text-xs muted tabular-nums">{activeFrame} / {frameCount} · +{fmt((activeDay??result.start_day)-result.start_day)}天</span>
      </div>
      <div className="grid gap-5 lg:grid-cols-[180px_minmax(0,1fr)] mt-5">
        <div className="flex flex-col items-center justify-center border rounded-lg p-3"><img src={humanImage} alt="通用人体解剖示意" className="w-full max-w-[180px] h-[290px] object-contain" /><p className="text-xs muted text-center">解剖位置示意，非患者影像</p></div>
        <div className="min-w-0"><div className="grid grid-cols-2 xl:grid-cols-4 gap-2">{["afp","tumor_size_cm","albumin","tbil"].map(k=><button key={k} onClick={()=>setFeature(k)} aria-pressed={feature===k} className="rounded-lg border p-3 text-left" style={{borderColor:feature===k?"#d12436":undefined}}><p className="text-xs muted">{labels[k]}</p><p className="text-2xl font-semibold mt-2">{fmt(activeState?.[k])}</p><p className="text-xs muted">{units[k]}</p></button>)}</div>
        <div className="mt-5"><p className="text-xs muted mb-3">时间轴 · 选择真实推理步骤</p><div className="flex gap-2 flex-wrap">{[result.start_day,...result.predictions.map(p=>p.day)].map((day,i)=><button key={i} onClick={()=>{setPlaying(false);setFrame(i)}} aria-pressed={activeFrame===i} className="flex-1 min-w-[70px] border rounded-lg p-3 text-xs" style={{borderColor:activeFrame===i?"#d12436":undefined}}><span style={{color:activeFrame===i?"#d12436":undefined}}>●</span><br/>{i===0?"当前":"+"+fmt(day-result.start_day)+"天"}</button>)}</div></div>
        <div className="mt-5"><p className="text-xs muted mb-2">当前隐状态 · {latent[activeFrame]?.length ?? 0}维</p><div className="grid gap-px" style={{gridTemplateColumns:"repeat(32,minmax(0,1fr))"}}>{latent[activeFrame]?.map((v,i)=><div key={i} title={String(v)} className="aspect-square rounded-[1px]" style={{background:v<0?"#555":"#d12436",opacity:.12+.88*Math.abs(v)/scale}}/>)}</div><p className="text-xs muted mt-2">灰色负值 / 红色正值，维度不直接代表临床风险。</p></div></div>
      </div></section>
      <section className="panel p-5">
        <div className="flex items-center justify-between gap-3"><div><p className="text-xs muted tracking-widest">CLINICAL STATE / SYNCHRONIZED</p><h2 className="text-lg font-semibold mt-1">多指标同步演化</h2></div><span className="text-xs muted">同一时间点 · Day {activeDay}</span></div>
        <div className="grid gap-3 mt-4 sm:grid-cols-2 xl:grid-cols-4">{["afp","tumor_size_cm","albumin","tbil","alt","ast","platelet","inr"].map(k=>{
          const initial=result.history.at(-1)?.features[k]
          const series=[{day:result.start_day,value:initial??null},...result.predictions.map(p=>({day:p.day,value:p.features[k]??null}))]
          const value=series[activeFrame]?.value
          const delta=typeof initial==="number"&&typeof value==="number"?value-initial:null
          return <div key={k} className="rounded-lg border p-3" style={{borderColor:feature===k?"#d12436":undefined}}>
            <button className="w-full text-left" onClick={()=>setFeature(k)} aria-pressed={feature===k}><p className="text-xs muted">{labels[k]} · {k.toUpperCase()}</p><p className="text-2xl font-semibold tabular-nums mt-2">{fmt(value)} <span className="text-xs muted font-normal">{units[k]}</span></p></button>
            <ResponsiveContainer width="100%" height={100}><ComposedChart data={series} margin={{top:8,right:8,bottom:8,left:8}}><XAxis dataKey="day" type="number" domain={["dataMin","dataMax"]} hide/><YAxis domain={["auto","auto"]} hide/><Tooltip formatter={(v)=>[String(v),labels[k]]}/><ReferenceLine x={activeDay} stroke="#999" strokeDasharray="3 3"/><Line dataKey="value" stroke={feature===k?"#d12436":"#888"} strokeWidth={1.8} dot={{r:2}} isAnimationActive={false} connectNulls={false}/></ComposedChart></ResponsiveContainer>
            <p className="text-xs muted">较起点 {delta===null?"—":(delta>0?"+":"")+fmt(delta)} {units[k]}</p>
          </div>
        })}</div><p className="text-xs muted mt-3">各指标使用独立纵轴，不能直接比较曲线斜率。缺失值显示为 —。</p>
      </section>
      {scenarios.length>0 && <section className="panel p-5"><p className="text-xs muted tracking-widest">SCENARIO TRAJECTORIES</p><h2 className="text-lg font-semibold mt-1">未来情景轨迹 · {labels[feature]??feature}</h2><p className="text-xs muted mt-2">同一起点、同一指标、统一坐标轴；对照条件采用预设相对干预强度，不代表真实剂量或因果疗效。</p>
        <ResponsiveContainer width="100%" height={260}><ComposedChart data={[{day:result.start_day,primary:result.history.at(-1)?.features[feature],...Object.fromEntries(scenarios.map((q,i)=>["scenario"+i,q.result.history.at(-1)?.features[feature]]))},...result.predictions.map(p=>({day:p.day,primary:p.features[feature],...Object.fromEntries(scenarios.map((q,i)=>["scenario"+i,q.result.predictions.find(v=>v.day===p.day)?.features[feature]??null]))}))]}><CartesianGrid stroke="var(--border)" vertical={false}/><XAxis dataKey="day" type="number" domain={["dataMin","dataMax"]}/><YAxis domain={["auto","auto"]}/><Tooltip/><Legend/><ReferenceLine x={activeDay} stroke="#888" strokeDasharray="3 3"/><Line dataKey="primary" name={modality+" · 选定条件"} stroke="#d12436" strokeWidth={2.5} isAnimationActive={false} connectNulls={false}/>{scenarios.map((q,i)=><Line key={q.modality} dataKey={"scenario"+i} name={q.modality+" · 对照条件"} stroke={i===0?"#777":"#aaa"} strokeDasharray={i===0?"5 3":"2 4"} strokeWidth={2} isAnimationActive={false} connectNulls={false}/>)}</ComposedChart></ResponsiveContainer>
      </section>}
      {scenarios.length>0 && <section className="panel p-5"><h2 className="font-semibold">治疗情景分支 · {labels[feature]??feature}</h2><p className="text-xs muted mt-1">相同患者、起点与预测时间；仅比较模型响应，不代表因果疗效。</p><div className="grid gap-3 mt-4 md:grid-cols-3">{[{modality,result},...scenarios].map((s,i)=><div key={s.modality} className="border rounded-lg p-3"><p className="text-xs muted">{i===0?"选定条件 · ":"对照条件 · "}{s.modality}</p><p className="text-xl font-semibold mt-2">{fmt(activeFrame===0?s.result.history.at(-1)?.features[feature]:s.result.predictions[activeFrame-1]?.features[feature])} <span className="text-xs muted">{units[feature]}</span></p><svg viewBox="0 0 160 50" className="w-full mt-2" role="img" aria-label="情景预测趋势">{(()=>{const a=[s.result.history.at(-1)?.features[feature],...s.result.predictions.map(p=>p.features[feature])];const all=[result,...scenarios.map(q=>q.result)].flatMap(q=>[q.history.at(-1)?.features[feature],...q.predictions.map(p=>p.features[feature])]).filter((v):v is number=>typeof v==="number"&&Number.isFinite(v));const lo=Math.min(...all),hi=Math.max(...all);return a.slice(1).map((v,j)=>typeof v==="number"&&typeof a[j]==="number"?<line key={j} x1={5+j*150/(a.length-1)} x2={5+(j+1)*150/(a.length-1)} y1={45-40*(a[j]!-lo)/(hi-lo||1)} y2={45-40*(v-lo)/(hi-lo||1)} stroke={i===0?"#d12436":"#888"} strokeWidth="2"/>:null)})()}</svg></div>)}</div></section>}
      <div className="grid grid-cols-2 lg:grid-cols-5 gap-3">{[["Model",modelId + (result.model_version ? " · " + result.model_version : "")],["Patient",result.patient_id],["Latent dimensions",result.initial_latent.length],["Forecast steps",result.predictions.length],["Calibration",result.calibrated===true?"Conformal":result.calibrated===false?"Gaussian":"N/A"]].map(([k,v])=><div key={k} className="panel p-4"><div className="text-xs muted">{k}</div><div className="text-xl font-semibold mt-2">{v}</div></div>)}</div>
      <section className="panel p-5"><div className="flex justify-between items-center gap-3 mb-4"><h2 className="text-sm font-semibold">未来临床轨迹</h2><select className="control" value={feature} onChange={e=>setFeature(e.target.value)}>{Object.keys(units).map(k=><option key={k} value={k}>{labels[k]??k}</option>)}</select></div>{result.predictions.some(p=>p.intervals) && <div className="flex gap-3 items-center mb-3"><select className="control" value={level} onChange={e=>setLevel(e.target.value)}><option value="all">All intervals · 80 / 90 / 95%</option>{["80","90","95"].map(v=><option key={v} value={v}>{v}% PI</option>)}</select><span className="text-xs muted">{result.calibrated?"患者级 Conformal 校准 · 按步长及指标分别覆盖":"未经校准 · 边际预测区间"} · 非临床风险保证 · 起点收拢仅为视觉连接</span></div>}{alternate && <p className={`text-xs mb-3 ${pointsEqual?"muted":"text-red-500"}`}>{pointsEqual?"Point predictions and latent states identical":"Point/latent equality check failed"} · Shared axis · dashed band: alternate method</p>}<p className="text-xs muted mb-3">{result.coverage_warning}</p><p className="text-xs muted mb-3">{feature} · {units[feature]} · Day from index</p><ResponsiveContainer width="100%" height={320}><ComposedChart data={chart}><CartesianGrid stroke="var(--border)" vertical={false}/><XAxis dataKey="day" type="number" domain={["dataMin","dataMax"]}/><YAxis domain={["auto","auto"]}/><Tooltip/><Legend/><ReferenceLine x={result.start_day} stroke="#888" strokeDasharray="4 4"/>{activeFrame>0 && <ReferenceLine x={activeDay} stroke="#d12436" strokeWidth={1.5} label={{value:"当前播放位置",fontSize:10,fill:"#d12436"}}/>}{hasIntervals && levels.filter(l=>level==="all"||level===l).map(l=><Area key={l} type="linear" dataKey={"band"+l} name={`${l}% PI`} stroke="none" fill="#dc2626" fillOpacity={level==="all" ? (l==="95"?0.09:l==="90"?0.14:0.22) : 0.22} connectNulls={false} isAnimationActive={false}/>)}{alternate && <Area dataKey="alternateBand" name={`${alternate.calibrated?"Conformal":"Gaussian"} ${level==="all"?"90":level}% PI · comparison`} type="linear" stroke="#a1a1aa" strokeDasharray="4 4" fill="#a1a1aa" fillOpacity={0.08} connectNulls={false} isAnimationActive={false}/>}<Line isAnimationActive={false} dataKey="history" name="历史观测" stroke="#777777" connectNulls={false}/><Line isAnimationActive={false} dataKey="actual" name="后续观测" stroke="#222222" connectNulls={false}/><Line isAnimationActive={false} dataKey="prediction" name="模型预测" stroke="#dc2626" connectNulls={false}/></ComposedChart></ResponsiveContainer></section>
      <StateSpace paths={statePaths} frame={activeFrame} onFrame={i=>{setPlaying(false);setFrame(i)}}/>
      <section className="panel p-5"><div className="flex items-center justify-between gap-3"><div><p className="text-xs muted tracking-widest">STATE SPACE / LATENT DYNAMICS</p><h2 className="mt-1 text-lg font-semibold">患者隐状态演化</h2></div><span className="text-xs muted">{result.initial_latent.length} 维</span></div>
      <div className="grid gap-5 lg:grid-cols-2 mt-5">
        <div><p className="text-sm font-medium">距离初始状态的变化</p><svg viewBox="0 0 420 160" className="w-full mt-2" role="img" aria-label="隐状态到初始状态的欧氏距离">{[30,60,90,120].map(y=><line key={y} x1="35" x2="405" y1={y} y2={y} stroke="#888" strokeOpacity=".18"/>)}<polyline points={distances.map((v,i)=>(35+i*370/Math.max(1,frameCount))+","+(120-v/maxDistance*90)).join(" ")} fill="none" stroke="#888" strokeWidth="1.5"/><polyline points={distances.slice(0,activeFrame+1).map((v,i)=>(35+i*370/Math.max(1,frameCount))+","+(120-v/maxDistance*90)).join(" ")} fill="none" stroke="#d12436" strokeWidth="2.5"/>{distances.map((v,i)=><g key={i}><circle cx={35+i*370/Math.max(1,frameCount)} cy={120-v/maxDistance*90} r={i===activeFrame?5:3} fill={i===activeFrame?"#d12436":"#999"}/><text x={35+i*370/Math.max(1,frameCount)} y="145" fontSize="10" textAnchor="middle" fill="#888">{i===0?"当前":"T+"+i}</text></g>)}</svg><p className="text-xs muted">当前距离：{fmt(distances[activeFrame])} · 欧氏距离</p></div>
        <div><p className="text-sm font-medium">相邻状态变化幅度</p><div className="mt-4 space-y-3">{increments.slice(1).map((v,i)=><button key={i} onClick={()=>{setPlaying(false);setFrame(i+1)}} className="flex w-full items-center gap-3 text-xs"><span className="w-12 muted">T+{i+1}</span><span className="flex-1 h-3 rounded-sm bg-neutral-500/10 overflow-hidden"><span className="block h-full rounded-sm" style={{width:(v/maxIncrement*100)+"%",background:activeFrame===i+1?"#d12436":"#999"}}/></span><span className="w-16 text-right tabular-nums">{fmt(v)}</span></button>)}</div></div>
      </div><p className="text-xs muted mt-4">直接计算自模型隐状态向量；距离仅表示表征变化，不代表疾病严重程度、风险或治疗效果。</p></section>
      <details className="panel p-5" open={technical} onToggle={e=>setTechnical(e.currentTarget.open)}><summary className="cursor-pointer text-sm font-medium">模型技术详情 · 完整状态矩阵与预测明细</summary><div className="space-y-5 mt-4"><section><h2 className="text-sm font-semibold mb-4">Latent state evolution · {result.initial_latent.length}D</h2><div className="overflow-x-auto"><div className="min-w-[640px] space-y-1">{latent.map((row,i)=><div key={i} className="flex gap-1 items-center"><span className="text-xs muted w-10 shrink-0">T+{i}</span><div className="flex flex-1 gap-px">{row.map((v,j)=><div key={j} title={"Dimension "+(j+1)+": "+v.toFixed(4)} className="flex-1 h-5 rounded-[1px]" style={{background:v<0?"#555555":"#dc2626",opacity:0.08+0.92*Math.abs(v)/scale}}/>)}</div></div>)}</div></div><p className="text-xs muted mt-3">灰色负值 / 红色正值 · 全图统一绝对值尺度 · 隐状态维度无直接临床含义</p></section>
      <section className="panel overflow-x-auto"><h2 className="p-4 text-sm font-semibold">Clinical outputs · {feature}</h2><table className="w-full text-xs text-left"><thead><tr>{["Step","Day","Forecast","Actual","Absolute error","90% Lower","90% Upper","90% Width"].map(k=><th key={k} className="p-3 muted">{k}</th>)}</tr></thead><tbody>{result.predictions.map(p=>{const a=result.actual.find(v=>v.day===p.day)?.features[feature];return <tr key={p.step} className="border-t border-border"><td className="p-3">{p.step}</td><td className="p-3">{p.day}</td><td className="p-3">{fmt(p.features[feature])}</td><td className="p-3">{fmt(a)}</td><td className="p-3">{fmt(a==null?null:Math.abs(a-p.features[feature]))}</td><td className="p-3">{fmt(p.intervals?.["90"]?.[feature]?.lower)}</td><td className="p-3">{fmt(p.intervals?.["90"]?.[feature]?.upper)}</td><td className="p-3">{fmt(p.intervals?.["90"]?.[feature] ? p.intervals["90"][feature].upper-p.intervals["90"][feature].lower : null)}</td></tr>})}</tbody></table></section></div></details><section className="panel p-5"><div className="flex flex-wrap items-center justify-between gap-3"><div><p className="text-xs muted tracking-widest">SIMULATION REPORT / V1.0</p><h2 className="text-lg font-semibold mt-1">患者仿真报告</h2></div><Button variant="outline" onClick={exportReport}>导出 JSON 报告</Button></div>
      <div className="grid gap-3 mt-4 sm:grid-cols-2 lg:grid-cols-4">{[["患者编号",result.patient_id],["模型",mutation.data?.payload.model_id??modelId],["模型版本",result.model_version??"未提供"],["预测起点","Day "+result.start_day],["预测终点","Day "+(result.predictions.at(-1)?.day??result.start_day)],["推演方式",result.mode==="replay"?"历史回放":"情景推演"],["治疗条件",result.mode==="replay"?"历史记录":mutation.data?.payload.modality??"—"],["预测区间",result.predictions.some(p=>p.intervals)?"模型已返回":"未提供"]].map(([k,v])=><div key={k} className="border rounded-lg p-3 min-w-0"><p className="text-xs muted">{k}</p><p className="text-sm font-medium mt-2 break-all">{v}</p></div>)}</div>
      <div className="overflow-x-auto mt-4"><table className="w-full text-xs text-left"><thead><tr>{["临床指标","起点观测","终点预测","变化量","终点90%预测区间"].map(k=><th key={k} className="p-3 muted">{k}</th>)}</tr></thead><tbody>{Object.keys(units).map(k=>{const a=result.history.at(-1)?.features[k],last=result.predictions.at(-1),b=last?.features[k],pi=last?.intervals?.["90"]?.[k];return <tr key={k} className="border-t border-border"><td className="p-3">{labels[k]??k} <span className="muted">{units[k]}</span></td><td className="p-3">{fmt(a)}</td><td className="p-3">{fmt(b)}</td><td className="p-3">{fmt(a==null||b==null?null:b-a)}</td><td className="p-3">{pi?fmt(pi.lower)+" — "+fmt(pi.upper):"—"}</td></tr>})}</tbody></table></div>
      <div className="mt-4 border rounded-lg p-3 text-xs muted space-y-2"><p>终点隐状态距离：{fmt(distances.at(-1))} · 欧氏距离，不代表疾病严重程度。</p><p>对照情景：{scenarios.length?scenarios.map(q=>q.modality).join(" / "):"未运行"}。完整轨迹与区间包含在 JSON 导出中。</p><p>研究用途 · 合成数据 · 非临床诊疗建议。{result.coverage_warning}</p></div></section><p className="text-xs muted">{result.warning} 原始输出未作临床范围修正。</p></>}
  </div>
}
