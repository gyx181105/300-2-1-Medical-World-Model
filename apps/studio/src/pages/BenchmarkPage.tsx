import BenchmarkJobs from "./BenchmarkJobs"
import ObservationBenchmark from "./ObservationBenchmark"
import DynamicsBenchmark from "./DynamicsBenchmark"
import RobustnessLab from "./RobustnessLab"
import { useState } from "react"
import { Link, useSearchParams } from "react-router-dom"
import { useQuery, useQueries } from "@tanstack/react-query"
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from "recharts"
import { fetchRuns, fetchRun, fetchHistory } from "../lib/api"

type BenchmarkTab =
  | "jobs"
  | "observation"
  | "dynamics"
  | "independent"
  | "probability"
  | "experiments"
  | "robustness"

const BENCHMARK_TABS = [
  "jobs",
  "observation",
  "dynamics",
  "independent",
  "probability",
  "experiments",
  "robustness",
] as const satisfies readonly BenchmarkTab[]

function parseBenchmarkTab(value: string | null): BenchmarkTab {
  return (BENCHMARK_TABS as readonly string[]).includes(value ?? "")
    ? (value as BenchmarkTab)
    : "jobs"
}

function parseReportIds(params: URLSearchParams): string[] {
  const multi = params.get("reports")
  if (multi) {
    return [...new Set(multi.split(",").map((id) => id.trim()).filter(Boolean))]
  }
  const single = params.get("report")
  return single ? [single] : []
}

type Metric = { horizon: number; mse: number; baseline_mse: number; count?: number }
type Feature = { normalized_rmse: number; mae: number }
const colors = ["#dc2626","#2563eb","#0d9488","#9333ea","#d97706"]
const fmt = (n: number | null | undefined) => typeof n === "number" && Number.isFinite(n) ? n.toFixed(6) : "—"

type ProbabilityMetric = { horizon?: number; count: number; mse: number; nll: number; crps: number; intervals: Record<string,{picp:number;mpiw:number;ace:number}> }
type ProbabilityReport = { models: Record<string,{overall:ProbabilityMetric;rollout:ProbabilityMetric[]}>; point_prediction_unchanged:boolean; fit_patients?:number; test_patients?:number }
function ProbabilityBenchmark() {
  const query = useQuery({queryKey:["probability-benchmark"],queryFn:async()=>{
    const response=await fetch("/api/v1/training/runs/benchmark/probability",{cache:"no-store"})
    if(!response.ok) throw new Error("Benchmark API "+response.status)
    return (await response.json() as {reports:{id:string;report:ProbabilityReport}[]}).reports
  },refetchInterval:10000})
  const [id,setId]=useState("")
  const [metric,setMetric]=useState<"nll"|"crps">("crps")
  const selected=query.data?.find(r=>r.id===id)??query.data?.[0]
  const models=Object.entries(selected?.report.models??{})
  const horizons=[...new Set(models.flatMap(([,m])=>m.rollout.map(v=>v.horizon)))].sort((a,b)=>(a??0)-(b??0))
  const data=horizons.map(h=>Object.assign({horizon:h},...models.map(([name,m])=>({[name]:m.rollout.find(v=>v.horizon===h)?.[metric]}))))
  return <section className="panel p-4 space-y-4">
    <h2 className="text-lg font-semibold">Probability Benchmark · B-03</h2>
    <p className="text-xs muted">Previously inspected independent synthetic test cohort · window-level metrics · normalized space · research only</p>
    {query.isPending&&<p>Loading reports…</p>}
    {query.error&&<p role="alert">{String(query.error)}</p>}
    {!query.isPending&&!query.error&&!selected&&<p className="text-sm muted">No B-03 report. Run scripts/benchmark_probability.py first.</p>}
    {selected&&<>
      <div className="flex flex-wrap gap-3"><select className="control" value={selected.id} onChange={e=>setId(e.target.value)}>{query.data?.map(r=><option key={r.id}>{r.id}</option>)}</select><select className="control" value={metric} onChange={e=>setMetric(e.target.value as typeof metric)}><option value="crps">CRPS</option><option value="nll">NLL</option></select></div>
      <p className="text-xs muted">Fit patients: {selected.report.fit_patients??"—"} · Test patients: {selected.report.test_patients??"—"} · Point prediction check: {selected.report.point_prediction_unchanged?"Passed":"Not verified"}</p>
      <div className="overflow-x-auto"><table className="w-full text-xs text-left"><thead><tr>{["Model","MSE","NLL ↓","CRPS ↓","PICP90","MPIW90","ACE90"].map(v=><th key={v} className="p-3">{v}</th>)}</tr></thead><tbody>{models.map(([name,m])=><tr key={name} className="border-t border-border"><td className="p-3">{name}</td><td>{fmt(m.overall.mse)}</td><td>{fmt(m.overall.nll)}</td><td>{fmt(m.overall.crps)}</td><td>{m.overall.intervals?.["90"]?.picp==null?"—":(100*m.overall.intervals["90"].picp).toFixed(2)+"%"}</td><td>{fmt(m.overall.intervals?.["90"]?.mpiw)}</td><td>{fmt(m.overall.intervals?.["90"]?.ace)}</td></tr>)}</tbody></table></div>
      <ResponsiveContainer width="100%" height={300}><LineChart data={data}><CartesianGrid vertical={false} stroke="var(--border)"/><XAxis dataKey="horizon"/><YAxis domain={["auto","auto"]}/><Tooltip/><Legend/>{models.map(([name],i)=><Line key={name} dataKey={name} stroke={colors[i%colors.length]} strokeWidth={2}/>)}</LineChart></ResponsiveContainer>
    </>}
  </section>
}

type PointMetric = { mse:number; rmse:number; baseline_mse:number; baseline_rmse:number; improvement:number|null; count:number }
type HeatCell = {count?:number; normalized_rmse:number|null; baseline_rmse?:number|null; mae:number|null; rmse:number|null}
type IndependentReport = {
  test_patients:number; max_horizon:number; shared_evaluation_protocol?:boolean; j_u_point_weights_equal?:boolean;
  previously_inspected_test?:boolean; elapsed_seconds?:number;
  model_provenance?:Record<string,unknown>;
  models:Record<string,{overall:PointMetric;rollout:(PointMetric & {horizon:number})[];per_feature?:Record<string,HeatCell>;per_horizon_feature?:Record<string,Record<string,HeatCell>>}>
}
const pct=(n:number|null|undefined)=>n==null?"—":(n*100).toFixed(2)+"%"
const heatFeatures=[["afp","AFP","ng/mL"],["alt","ALT","U/L"],["ast","AST","U/L"],["tbil","TBIL","μmol/L"],["albumin","Albumin","g/L"],["inr","INR",""],["platelet","Platelet","10⁹/L"],["creatinine","Creatinine","mg/dL"],["tumor_size_cm","Tumor Size","cm"],["tumor_number","Tumor Number","count"]]
function ClinicalHeatmap({report}:{report:IndependentReport}){
  const [model,setModel]=useState("mwm-j-v01")
  const [metric,setMetric]=useState<"rmse"|"mse"|"gain"|"mae">("rmse")
  const names=Object.keys(report.models)
  const name=names.includes(model)?model:names[0]
  const run=report.models[name]
  const cell=(m:typeof run,f:string,h:number)=>m?.per_horizon_feature?.[String(h)]?.[f]??(h===1?m?.per_feature?.[f]:undefined)
  const value=(c:HeatCell|undefined)=>{
    if(!c||c.count===0)return null
    const n=c.normalized_rmse,b=c.baseline_rmse
    const v=metric==="mae"?c.mae:metric==="rmse"?n:metric==="mse"?n==null?null:n*n:n!=null&&b!=null&&b>0?1-(n/b)**2:null
    return typeof v==="number"&&Number.isFinite(v)?v:null
  }
  const hs=[1,2,3,4,5]
  const scale=(f?:string)=>Math.max(1e-12,...Object.values(report.models).flatMap(m=>heatFeatures.filter(([k])=>!f||k===f).flatMap(([k])=>hs.map(h=>Math.abs(value(cell(m,k,h))??0)))))
  const global=scale()
  return <section className="panel p-4 space-y-4">
    <div className="flex flex-wrap justify-between gap-3"><div><h3 className="font-semibold">Clinical Prediction Heatmap</h3><p className="text-xs text-muted-foreground">10 features × 5 forecast horizons</p></div><div className="flex flex-wrap gap-2"><select aria-label="Model" className="control" value={name} onChange={e=>setModel(e.target.value)}>{names.map(n=><option key={n}>{n}</option>)}</select><select aria-label="Metric" className="control" value={metric} onChange={e=>setMetric(e.target.value as typeof metric)}><option value="rmse">Normalized RMSE</option><option value="mse">Normalized MSE</option><option value="gain">Baseline improvement</option><option value="mae">Raw MAE</option></select></div></div>
    {!run?.per_horizon_feature&&<p className="text-xs text-amber-500">Legacy report: only T+1 feature metrics available. Regenerate B-04 with the updated evaluator.</p>}
    <div className="overflow-x-auto"><table className="w-full text-xs border-separate border-spacing-1"><thead><tr><th className="text-left p-2">Feature</th>{hs.map(h=><th key={h}>T+{h}</th>)}</tr></thead><tbody>{heatFeatures.map(([f,label,unit])=><tr key={f}><th className="text-left font-medium p-2 whitespace-nowrap">{label}{metric==="mae"&&unit?" ("+unit+")":""}</th>{hs.map(h=>{const c=cell(run,f,h),v=value(c),a=v==null?0:Math.min(1,Math.abs(v)/(metric==="mae"?scale(f):global));return <td key={h} className="text-center rounded p-3 tabular-nums bg-muted" style={v==null?undefined:{backgroundColor:"rgba("+(metric==="gain"&&v>=0?"22,163,74":"220,38,38")+","+(.08+.65*a)+")"}} title={label+" · T+"+h+" · count: "+(c?.count??"unknown")+" · value: "+(v??"unavailable")}>{v==null?"—":metric==="gain"?pct(v):v.toPrecision(4)}</td>})}</tr>)}</tbody></table></div>
    <p className="text-xs text-muted-foreground">{metric==="gain"?"Green: improvement; red: deterioration; intensity: absolute gain.":metric==="mae"?"Raw MAE uses a separate color scale per feature because units differ.":"Darker red indicates larger error; shared scale across all models in this report."} Gray: unavailable. Hover for sample count.</p>
  </section>
}
function IndependentBenchmark(){
  const q=useQuery({queryKey:["independent-benchmark"],queryFn:async()=>{
    const res=await fetch("/api/v1/training/runs/benchmark/independent",{cache:"no-store"})
    if(!res.ok) throw new Error("Benchmark API "+res.status)
    return (await res.json() as {reports:{id:string;report:IndependentReport}[]}).reports
  },refetchInterval:10000})
  const [id,setId]=useState("")
  const [metric,setMetric]=useState<"mse"|"rmse">("mse")
  const selected=q.data?.find(r=>r.id===id)??q.data?.[0]
  const report=selected?.report
  const models=Object.entries(report?.models??{}).sort((a,b)=>a[1].overall.mse-b[1].overall.mse)
  const best=models[0]
  const horizons=[...new Set(models.flatMap(([,m])=>m.rollout.map(v=>v.horizon)))].sort((a,b)=>a-b)
  const features=[...new Set(models.flatMap(([,m])=>Object.keys(m.per_feature??{})))]
  const data=horizons.map(h=>({horizon:"T+"+h, persistence:best?.[1].rollout.find(v=>v.horizon===h)?.[metric==="mse"?"baseline_mse":"baseline_rmse"],...Object.fromEntries(models.map(([name,m])=>[name,m.rollout.find(v=>v.horizon===h)?.[metric]]))}))
  return <section className="space-y-4">
    <div className="panel p-4 space-y-3">
      <h2 className="text-lg font-semibold">Independent Benchmark · B-04</h2>
      <p className="text-xs text-muted-foreground">Synthetic development cohort · normalized clinical space · research only. Not a locked confirmatory test.</p>
      {q.isPending&&<p>Loading reports…</p>}
      {q.error&&<p role="alert">{String(q.error)}</p>}
      {!q.isPending&&!q.error&&!report&&<p>No B-04 report. Run scripts/benchmark_independent.py first.</p>}
      {selected&&<select className="control" value={selected.id} onChange={e=>setId(e.target.value)}>{q.data?.map(r=><option key={r.id}>{r.id}</option>)}</select>}
    </div>
    {report&&best&&<>
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">{[["Test patients",report.test_patients],["Best overall MSE",fmt(best[1].overall.mse)],["Gain vs persistence",pct(best[1].overall.improvement)],["Model versions",models.length]].map(([label,value])=><div key={label} className="panel p-4"><p className="text-xs text-muted-foreground">{label}</p><p className="text-xl font-semibold tabular-nums mt-2">{value}</p></div>)}</div>
      <div className="panel p-4 space-y-3"><h3 className="font-semibold text-sm">Overall MSE · lower is better</h3>{[["Persistence",best[1].overall.baseline_mse] as const,...models.map(([name,m])=>[name,m.overall.mse] as const)].map(([name,value])=><div key={name}><div className="flex justify-between text-xs mb-1"><span>{name}</span><span className="tabular-nums">{fmt(value)}</span></div><div className="h-3 bg-muted rounded overflow-hidden"><div className="h-full rounded" style={{width:(100*value/Math.max(1e-12,best[1].overall.baseline_mse,...models.map(([,m])=>m.overall.mse)))+"%",background:name==="Persistence"?"#888":colors[models.findIndex(([n])=>n===name)%colors.length]}}/></div></div>)}</div>
      <div className="panel p-4"><div className="flex justify-between items-center mb-4"><h3 className="text-sm font-semibold">Multi-step prediction</h3><select className="control" value={metric} onChange={e=>setMetric(e.target.value as typeof metric)}><option value="mse">MSE</option><option value="rmse">RMSE</option></select></div><ResponsiveContainer width="100%" height={320}><LineChart data={data}><CartesianGrid vertical={false} stroke="var(--border)"/><XAxis dataKey="horizon"/><YAxis/><Tooltip/><Legend/><Line dataKey="persistence" name="Persistence" stroke="#888" strokeDasharray="5 4" dot={false}/>{models.map(([name],i)=><Line key={name} dataKey={name} stroke={colors[i%colors.length]} strokeWidth={2} strokeDasharray={name==="mwm-u-v01"?"5 3":undefined} isAnimationActive={false}/>)}</LineChart></ResponsiveContainer><p className="text-xs text-muted-foreground">J and U curves may overlap because U freezes the J point predictor.</p></div>
      <div className="panel overflow-x-auto"><table className="w-full text-xs text-left"><thead><tr>{["Model","MSE","RMSE","Gain",...horizons.map(h=>"T+"+h+" MSE")].map(v=><th key={v} className="p-3">{v}</th>)}</tr></thead><tbody>{models.map(([name,m])=><tr key={name} className="border-t border-border"><td className="p-3">{name}</td><td>{fmt(m.overall.mse)}</td><td>{fmt(m.overall.rmse)}</td><td>{pct(m.overall.improvement)}</td>{horizons.map(h=><td key={h} className="p-3">{fmt(m.rollout.find(v=>v.horizon===h)?.mse)}</td>)}</tr>)}</tbody></table></div>
      <ClinicalHeatmap report={report}/>
      <div className="panel overflow-x-auto"><h3 className="p-4 text-sm font-semibold">T+1 feature metrics · normalized RMSE / raw MAE</h3><table className="w-full text-xs text-left"><thead><tr><th className="p-3">Feature</th>{models.map(([name])=><th key={name} className="p-3">{name}</th>)}</tr></thead><tbody>{features.map(f=><tr key={f} className="border-t border-border"><td className="p-3">{f}</td>{models.map(([name,m])=><td key={name} className="p-3">{fmt(m.per_feature?.[f]?.normalized_rmse)} / {fmt(m.per_feature?.[f]?.mae)}</td>)}</tr>)}</tbody></table></div>
      <div className="panel p-4 space-y-2"><h3 className="text-sm font-semibold">Verification & provenance</h3><p className="text-xs">Shared protocol: {report.shared_evaluation_protocol===true?"Passed":"Not recorded"} · J/U point weights: {report.j_u_point_weights_equal===true?"Passed":"Not recorded"}</p><details><summary className="text-xs cursor-pointer">Model checkpoint provenance</summary><pre className="text-xs whitespace-pre-wrap break-all mt-2">{JSON.stringify(report.model_provenance??{},null,2)}</pre></details></div>
    </>}
  </section>
}

export default function BenchmarkPage() {
  const [params, setParams] = useSearchParams()
  const tab = parseBenchmarkTab(params.get("tab"))
  const reportIds = parseReportIds(params)
  const comparisonId = params.get("comparison") ?? ""
  const reportKey = reportIds.join("|")

  function openTab(next: BenchmarkTab, reports: string[] | string = []) {
    const ids = (Array.isArray(reports) ? reports : reports ? [reports] : [])
      .map((id) => id.trim())
      .filter(Boolean)
    const nextParams = new URLSearchParams()
    nextParams.set("tab", next)
    if (ids.length === 1) nextParams.set("report", ids[0])
    if (ids.length > 1) nextParams.set("reports", ids.join(","))
    if (comparisonId) nextParams.set("comparison", comparisonId)
    setParams(nextParams)
  }

  const runs = useQuery({queryKey:["benchmark-runs"],queryFn:fetchRuns,refetchInterval:10000,enabled:tab==="experiments"})
  const available = (runs.data ?? []).filter(r=>r.model==="MWM-P" && r.status==="completed")
  const [selection,setSelection] = useState<string[] | null>(null)
  const ids = (selection ?? available.map(r=>r.id).slice(0,5)).filter(id=>available.some(r=>r.id===id))
  const details = useQueries({queries:(tab==="experiments"?ids:[]).map(id=>({queryKey:["benchmark-detail",id],queryFn:()=>fetchRun(id)}))})
  const histories = useQueries({queries:ids.map(id=>({queryKey:["benchmark-history",id],queryFn:()=>fetchHistory(id)}))})
  const models = details.flatMap((q,i)=>{
    if(!q.data?.evaluation) return []
    const test = q.data.evaluation.test as unknown as {rollout?:Metric[];per_feature?:Record<string,Feature>}
    return [{id:ids[i],key:"run"+i,color:colors[i%colors.length],detail:q.data,rollout:test.rollout??[],features:test.per_feature??{}}]
  })
  const horizons = [...new Set(models.flatMap(m=>m.rollout.map(v=>v.horizon)))].sort((a,b)=>a-b)
  const data = horizons.map(h=>Object.assign({horizon:h},...models.map(m=>({[m.key]:m.rollout.find(v=>v.horizon===h)?.mse,[m.key+"base"]:m.rollout.find(v=>v.horizon===h)?.baseline_mse}))))
  const epochs = [...new Set(histories.flatMap(q=>(q.data??[]).map(v=>v.epoch)))].sort((a,b)=>a-b)
  const curves = epochs.map(epoch=>Object.assign({epoch},...histories.map((q,i)=>({["run"+i]:q.data?.find(v=>v.epoch===epoch)?.val_loss}))))
  const features = [...new Set(models.flatMap(m=>Object.keys(m.features)))]
  return <div className="space-y-5">
    <header className="flex flex-wrap items-start justify-between gap-3">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Benchmark Center</h1>
        <p className="text-xs text-muted-foreground mt-1">
          Compare Baseline / Partial / Full · Focus on Dynamics clinical metrics · Research only
        </p>
      </div>
      {comparisonId ? (
        <Link
          className="control"
          to={`/algorithms?tab=batch&comparison=${encodeURIComponent(comparisonId)}`}
        >
          ← Algorithm Comparison
        </Link>
      ) : null}
    </header>
    <nav aria-label="Benchmark sections" className="flex flex-wrap items-center gap-2 border-b border-border pb-2">
      {(["jobs","dynamics","observation","probability","robustness"] as const).map(t=><button key={t} aria-current={tab===t?"page":undefined} onClick={()=>openTab(t)} className={"px-3 py-2 text-sm rounded-md "+(tab===t?"bg-muted font-semibold":"text-muted-foreground hover:bg-muted/50")}>{({jobs:"Run Benchmark",observation:"Observation",dynamics:"Dynamics",probability:"Uncertainty",robustness:"Robustness"})[t]}</button>)}
      <div className="ml-auto flex items-center gap-2">
        <select aria-label="Legacy Benchmark" className="control text-xs" value={tab==="independent"||tab==="experiments"?tab:""} onChange={e=>{const v=e.target.value;if(v==="independent"||v==="experiments")openTab(v)}}>
          <option value="" disabled>Legacy Benchmark</option>
          <option value="independent">MWM-P · Independent</option>
          <option value="experiments">MWM-P · Model Comparison</option>
        </select>
      </div>
    </nav>
    {tab==="jobs"&&(
      <div className="rounded-md border border-border bg-muted/20 px-3 py-2 text-xs text-muted-foreground">
        Recommended path: <span className="text-foreground font-medium">Run Benchmark</span> (Dynamics + temporal trio) → then open{" "}
        <button type="button" className="underline text-foreground" onClick={()=>openTab("dynamics")}>Dynamics</button>
        {" "}and choose <span className="text-foreground font-medium">Training reports</span> for an immediate comparison.
      </div>
    )}
    {(tab==="probability"||tab==="robustness"||tab==="independent"||tab==="experiments")&&<div className="rounded-md border border-border px-3 py-2 text-xs text-muted-foreground">MWM-P evaluation · Existing prediction-model tools. Observation and Dynamics adaptation is not yet available in this section.</div>}
    {tab==="jobs"&&<BenchmarkJobs onReport={(stage,id)=>openTab(stage,id)}/>}
    {tab==="dynamics"&&<DynamicsBenchmark key={reportKey} initialReports={reportIds}/>}
    {tab==="observation"&&<ObservationBenchmark key={reportKey} initialReports={reportIds}/>}
    {tab==="independent"&&<IndependentBenchmark/>}
    {tab==="probability"&&<ProbabilityBenchmark/>}
    {tab==="robustness"&&<RobustnessLab/>}
    {tab==="experiments"&&<>
    <section className="panel p-4 space-y-3"><h2 className="text-sm font-semibold">Experiments · Select up to 5</h2>
    {runs.isPending&&<p>Loading experiments…</p>}{runs.error&&<p role="alert">{String(runs.error)}</p>}
    {!runs.isPending&&!available.length&&<p className="text-sm text-muted-foreground">No completed MWM-P experiments found.</p>}
    <div className="flex flex-wrap gap-4">{available.map(r=><label key={r.id} className="flex gap-2 items-center text-sm"><input type="checkbox" checked={ids.includes(r.id)} disabled={!ids.includes(r.id)&&ids.length>=5} onChange={e=>setSelection(e.target.checked?[...ids,r.id]:ids.filter(id=>id!==r.id))}/>{r.id}</label>)}</div>
    <p className="text-xs text-muted-foreground">Compare only experiments with identical datasets, splits, normalization and evaluation protocols. These are not automatically verified.</p></section>
    {[...details,...histories].some(q=>q.isPending)&&<p className="text-sm">Loading experiment artifacts…</p>}
    {[...details,...histories].filter(q=>q.error).map((q,i)=><p key={i} role="alert" className="text-sm text-red-500">{String(q.error)}</p>)}
    {!!models.length&&<>
    <section className="panel overflow-x-auto"><table className="w-full text-xs text-left"><thead><tr>{["Experiment","Version","Best epoch","Step 1 MSE","Baseline improvement"].map(v=><th key={v} className="p-3">{v}</th>)}</tr></thead><tbody>{models.map(m=><tr key={m.id} className="border-t border-border"><td className="p-3">{m.id}</td><td className="p-3">{m.detail.version}</td><td className="p-3">{m.detail.best_epoch??"—"}</td><td className="p-3">{fmt(m.detail.test_mse)}</td><td className="p-3">{m.detail.improvement==null?"—":(100*m.detail.improvement).toFixed(2)+"%"}</td></tr>)}</tbody></table></section>
    <section className="panel p-4"><h2 className="text-sm font-semibold mb-4">Multi-step clinical MSE · Lower is better</h2><ResponsiveContainer width="100%" height={320}><LineChart data={data}><CartesianGrid vertical={false} stroke="var(--border)"/><XAxis dataKey="horizon"/><YAxis/><Tooltip/><Legend/>{models.flatMap(m=>[<Line key={m.key} dataKey={m.key} name={m.id} stroke={m.color} strokeWidth={2}/>,<Line key={m.key+"base"} dataKey={m.key+"base"} name={m.id+" baseline"} stroke={m.color} strokeDasharray="4 4" dot={false}/>])}</LineChart></ResponsiveContainer></section>
    <section className="panel overflow-x-auto"><table className="w-full text-xs text-left"><thead><tr><th className="p-3">Horizon</th>{models.map(m=><th key={m.id} className="p-3">{m.id} · MSE / improvement</th>)}</tr></thead><tbody>{horizons.map(h=><tr key={h} className="border-t border-border"><td className="p-3">T+{h}</td>{models.map(m=>{const v=m.rollout.find(v=>v.horizon===h);return <td key={m.id} className="p-3">{fmt(v?.mse)} / {v&&v.baseline_mse>0?((1-v.mse/v.baseline_mse)*100).toFixed(2)+"%":"—"}</td>})}</tr>)}</tbody></table></section>
    <section className="panel p-4"><h2 className="text-sm font-semibold mb-4">Validation objective · Compare identical loss definitions only</h2><ResponsiveContainer width="100%" height={280}><LineChart data={curves}><CartesianGrid vertical={false} stroke="var(--border)"/><XAxis dataKey="epoch" type="number"/><YAxis/><Tooltip/><Legend/>{ids.map((id,i)=><Line key={id} dataKey={"run"+i} name={id} stroke={colors[i%colors.length]} dot={false}/>)}</LineChart></ResponsiveContainer></section>
    <section className="panel overflow-x-auto"><h2 className="p-4 text-sm font-semibold">Feature metrics · NRMSE / raw MAE</h2><table className="w-full text-xs text-left"><thead><tr><th className="p-3">Feature</th>{models.map(m=><th key={m.id} className="p-3">{m.id}</th>)}</tr></thead><tbody>{features.map(f=><tr key={f} className="border-t border-border"><td className="p-3">{f}</td>{models.map(m=><td key={m.id} className="p-3">{fmt(m.features[f]?.normalized_rmse)} / {fmt(m.features[f]?.mae)}</td>)}</tr>)}</tbody></table></section>
    </>}
    </>}
  </div>
}
