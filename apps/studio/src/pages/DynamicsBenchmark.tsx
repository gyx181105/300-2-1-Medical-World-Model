import BenchmarkReportPicker from "./BenchmarkReportPicker"
import { useState } from "react"
import { useQuery } from "@tanstack/react-query"
import { LineChart, Line, XAxis, YAxis, Tooltip, Legend, ResponsiveContainer, CartesianGrid } from "recharts"

type Row = Record<string, number | null | undefined>
type Temporal = {zero_time_mse:number; origins:number; substeps:number; scenarios:{days:number;mse:number}[]}
type Run = { modified_at?:number; split?:string; provenance?:Record<string,unknown>; id:string; protocol_id:string; algorithm:{type:string}; config:Record<string,unknown>; history:Row[]; report:{best_epoch:number; test:{time_consistency?:Temporal; rollout:Row[]; per_feature:Record<string,Row>; per_horizon_feature?:Record<string,Record<string,Row>>}} }
const fmt=(v:unknown)=>typeof v==="number"&&Number.isFinite(v)?v.toPrecision(5):"—"
const colors=["#dc2626","#64748b","#0d9488","#2563eb","#9333ea","#0891b2"]
export default function DynamicsBenchmark({initialReports=[]}:{initialReports?:string[]}){
  const requested=[...new Set(initialReports.filter(Boolean))].slice(0,6)
  const [source,setSource]=useState("independent")
  const q=useQuery({queryKey:["dynamics-benchmark",source],queryFn:async()=>{
    const res=await fetch("/api/v1/training/runs/"+(source==="independent"?"benchmark/dynamics":"algorithms/dynamics"),{cache:"no-store"})
    if(!res.ok)throw new Error("API "+res.status)
    return (await res.json() as {runs:Run[]}).runs
  },refetchInterval:10000})
  const [group,setGroup]=useState("")
  const [selection,setSelection]=useState<string[]|null>(requested.length?requested:null)
  const [metric,setMetric]=useState("val_latent_loss")
  const [horizon,setHorizon]=useState("1")
  const [heatRun,setHeatRun]=useState("")
  const all=[...(q.data??[])].sort((a,b)=>(b.modified_at??0)-(a.modified_at??0)||a.id.localeCompare(b.id))
  const groups=[...new Set(all.map(r=>r.protocol_id))]
  const target=all.find(r=>requested.includes(r.id))
  const missing=requested.filter(id=>!all.some(r=>r.id===id))
  const active=groups.includes(group)?group:(target?.protocol_id??groups[0])
  const available=all.filter(r=>r.protocol_id===active)
  const shortName=(r:Run)=>String((r.config.encoder_config as {type?:string}|undefined)?.type??"Unknown")+" / "+r.algorithm.type+" / "+String((r.config.decoder_config as {type?:string}|undefined)?.type??"Unknown")+" · "+r.id.slice(-8)
  const runs=available.filter(r=>(selection??available.slice(0,6).map(v=>v.id)).includes(r.id))
  const epochs=[...new Set(runs.flatMap(r=>r.history.map(v=>Number(v.epoch))))].sort((a,b)=>a-b)
  const hs=[...new Set(runs.flatMap(r=>r.report.test.rollout.map(v=>Number(v.horizon))))].sort((a,b)=>a-b)
  const curves=epochs.map(epoch=>({epoch,...Object.fromEntries(runs.map(r=>[r.id,r.history.find(v=>v.epoch===epoch)?.[metric]]))}))
  const rollout=hs.map(h=>({h,...Object.fromEntries(runs.flatMap(r=>{const v=r.report.test.rollout.find(x=>x.horizon===h);return [[r.id,v?.mse],[r.id+" baseline",v?.baseline_mse]]}))}))
  const features=(r:Run)=>r.report.test.per_horizon_feature?.[horizon]??(horizon==="1"?r.report.test.per_feature:{})
  const keys=[...new Set(runs.flatMap(r=>Object.keys(features(r))))]
  const heat=runs.find(r=>r.id===heatRun)??runs[0]
  const heatKeys=Object.keys(heat?.report.test.per_feature??{})
  const temporal=runs.filter(r=>r.report.test.time_consistency)
  const days=[30,90,180]
  const temporalData=days.map(day=>({day,...Object.fromEntries(temporal.map(r=>[r.id,r.report.test.time_consistency?.scenarios.find(v=>v.days===day)?.mse]))}))
  return <div className="space-y-4">
    <section className="panel p-4 space-y-3"><h2 className="text-lg font-semibold">Dynamics Benchmark</h2>
      <p className="text-xs muted">{source==="independent"?"Research only · Groups use evaluation content fingerprints and separate validation/test splits. Historical training data identity is not proven.":"Research only · Training reports use recorded paths and splits, not verified content hashes."} No automatic ranking.</p>
      <select className="control" aria-label="Report source" value={source} onChange={e=>{setSource(e.target.value);setGroup("");setSelection(null)}}><option value="independent">Independent evaluation</option><option value="training">Training reports</option></select>
      {!!missing.length&&!q.isPending&&<p role="alert">Requested report{missing.length>1?"s":""} not found: {missing.join(", ")}</p>}
      {q.isPending&&<p>Loading…</p>}{q.error&&<p role="alert">{String(q.error)}</p>}
      {!q.isPending&&!all.length&&<p>No reports for this source. Run benchmark_dynamics.py or select training reports.</p>}
      {!!groups.length&&<select className="control" aria-label="Protocol group" value={active} onChange={e=>{setGroup(e.target.value);setSelection(null)}}>{groups.map(g=><option key={g} value={g}>{g.slice(0,12)} · {all.filter(r=>r.protocol_id===g).length} runs</option>)}</select>}
      <BenchmarkReportPicker items={all.map(r=>({id:r.id,group:r.protocol_id,architecture:String((r.config.encoder_config as {type?:string}|undefined)?.type??"Unknown")+" / "+r.algorithm.type+" / "+String((r.config.decoder_config as {type?:string}|undefined)?.type??"Unknown"),dataset:String(r.config.data??"—").split("/").filter(Boolean).pop()??"—",split:r.split??"test",modified_at:r.modified_at,mse:r.report.test.rollout[0]?.mse}))} active={active} selected={runs.map(r=>r.id)} onGroup={setGroup} onSelection={setSelection} onRefresh={()=>{void q.refetch()}} refreshing={q.isFetching}/>
    </section>
    {!!runs.length&&<>
    {source==="independent"&&<section className="panel p-4"><details><summary>Evaluation provenance</summary><pre className="text-xs whitespace-pre-wrap break-all">{JSON.stringify(runs.map(r=>({id:r.id,split:r.split,provenance:r.provenance})),null,2)}</pre></details></section>}
    <section className="panel overflow-x-auto"><table className="w-full text-xs text-left"><thead><tr>{["Run","Algorithm","Clinical λ","Time λ","Best epoch","Val latent","Val clinical","Evaluation latent MSE"].map(k=><th key={k} className="p-3">{k}</th>)}</tr></thead><tbody>{runs.map(r=>{const best=r.history.find(v=>v.epoch===r.report.best_epoch);return <tr key={r.id} className="border-t border-border"><td className="p-3" title={r.id}>{shortName(r)} · {r.split??"test"}</td><td>{r.algorithm.type}</td><td>{fmt(r.config.clinical_weight)}</td><td>{fmt(r.config.time_weight)}</td><td>{r.report.best_epoch}</td><td>{fmt(best?.val_latent_loss)}</td><td>{fmt(best?.val_clinical_loss)}</td><td>{fmt(r.report.test.rollout[0]?.mse)}</td></tr>})}</tbody></table></section>
    {source==="training"&&<section className="panel p-4"><h3 className="font-semibold mb-3">Validation convergence</h3><select className="control" value={metric} onChange={e=>setMetric(e.target.value)}><option value="val_latent_loss">Latent loss</option><option value="val_clinical_loss">Clinical loss</option></select><ResponsiveContainer width="100%" height={280}><LineChart data={curves}><CartesianGrid vertical={false}/><XAxis dataKey="epoch"/><YAxis/><Tooltip/><Legend/>{runs.map((r,i)=><Line key={r.id} dataKey={r.id} name={shortName(r)} stroke={colors[i]} dot={false}/>)}</LineChart></ResponsiveContainer></section>}
    <section className="panel p-4"><h3 className="font-semibold">Latent rollout · MSE</h3><ResponsiveContainer width="100%" height={300}><LineChart data={rollout}><CartesianGrid vertical={false}/><XAxis dataKey="h"/><YAxis/><Tooltip/><Legend/>{runs.flatMap((r,i)=>[<Line key={r.id} dataKey={r.id} name={shortName(r)} stroke={colors[i]}/>,<Line key={r.id+" baseline"} dataKey={r.id+" baseline"} name={shortName(r)+" baseline"} stroke={colors[i]} strokeDasharray="4 4"/>])}</LineChart></ResponsiveContainer></section>
    <section className="panel p-4 overflow-x-auto"><h3 className="font-semibold">Clinical metrics</h3><p className="text-xs muted">Baseline = decoded initial latent state, not last observed measurement. Missing metrics are not zero.</p><select className="control" value={horizon} onChange={e=>setHorizon(e.target.value)}>{[1,2,3,4,5].map(h=><option key={h} value={h}>T+{h}</option>)}</select><table className="w-full text-xs text-left"><thead><tr><th className="p-3">Feature</th>{runs.map(r=><th key={r.id} title={r.id}>{shortName(r)} · NRMSE / MAE / baseline MAE</th>)}</tr></thead><tbody>{keys.map(k=><tr key={k} className="border-t border-border"><td className="p-3">{k}</td>{runs.map(r=>{const v=features(r)[k];return <td key={r.id}>{fmt(v?.normalized_rmse)} / {fmt(v?.mae)} / {fmt(v?.baseline_mae)}</td>})}</tr>)}</tbody></table>{!keys.length&&<p className="text-sm muted">No metrics recorded for this horizon.</p>}</section>
    <section className="panel p-4 space-y-3 overflow-x-auto"><h3 className="font-semibold">Temporal Benchmark · Time consistency</h3><p className="text-xs muted">Fixed action, no new observations. Direct versus three substeps. Low consistency error alone does not establish forecast accuracy.</p>{!temporal.length?<p>Run the updated independent benchmark to generate temporal metrics.</p>:<><table className="w-full text-xs text-left"><thead><tr>{["Run","Zero-time MSE","Origins","Substeps","30d","90d","180d"].map(k=><th key={k} className="p-2">{k}</th>)}</tr></thead><tbody>{temporal.map(r=>{const t=r.report.test.time_consistency;return <tr key={r.id} className="border-t border-border"><td className="p-2" title={r.id}>{shortName(r)}</td><td>{fmt(t?.zero_time_mse)}</td><td>{t?.origins}</td><td>{t?.substeps}</td>{days.map(d=><td key={d}>{fmt(t?.scenarios.find(v=>v.days===d)?.mse)}</td>)}</tr>})}</tbody></table><ResponsiveContainer width="100%" height={260}><LineChart data={temporalData}><CartesianGrid vertical={false}/><XAxis dataKey="day" unit="d"/><YAxis/><Tooltip/><Legend/>{temporal.map((r,i)=><Line key={r.id} dataKey={r.id} name={shortName(r)} stroke={colors[i]}/>)}</LineChart></ResponsiveContainer></>}</section>
    <section className="panel p-4 space-y-3 overflow-x-auto">
      <h3 className="font-semibold">Clinical persistence · MAE improvement</h3>
      <p className="text-xs muted">Paired samples only. Green: improvement. Red: deterioration. Gray: unavailable or zero baseline error.</p>
      <select className="control" value={heat?.id??""} onChange={e=>setHeatRun(e.target.value)}>{runs.map(r=><option key={r.id} value={r.id}>{shortName(r)}</option>)}</select>
      <table className="w-full text-xs border-separate border-spacing-1"><thead><tr><th className="text-left">Feature</th>{[1,2,3,4,5].map(h=><th key={h}>T+{h}</th>)}</tr></thead><tbody>{heatKeys.map(k=><tr key={k}><th className="text-left p-2">{k}</th>{[1,2,3,4,5].map(h=>{const cell=heat?.report.test.per_horizon_feature?.[String(h)]?.[k]??(h===1?heat?.report.test.per_feature[k]:undefined);const v=cell?.persistence_mae_improvement;const ok=typeof v==="number"&&Number.isFinite(v);return <td key={h} className="rounded p-3 text-center tabular-nums bg-muted" style={ok?{backgroundColor:"rgba("+(v>=0?"22,163,74":"220,38,38")+","+(0.1+0.55*Math.min(1,Math.abs(v)))+")"}:undefined} title={"Paired count: "+fmt(cell?.persistence_count)+" · Model MAE: "+fmt(cell?.paired_model_mae)+" · Baseline MAE: "+fmt(cell?.persistence_mae)}>{ok?(v*100).toFixed(1)+"%":"—"}</td>})}</tr>)}</tbody></table>
    </section>
    </>}
  </div>
}
