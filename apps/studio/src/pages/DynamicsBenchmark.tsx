import BenchmarkReportPicker from "./BenchmarkReportPicker"
import { useState } from "react"
import { useQuery } from "@tanstack/react-query"
import { LineChart, Line, BarChart, Bar, XAxis, YAxis, Tooltip, Legend, ResponsiveContainer, CartesianGrid, ReferenceLine, LabelList } from "recharts"

type Row = Record<string, number | null | undefined>
type Temporal = {zero_time_mse:number; origins:number; substeps:number; scenarios:{days:number;mse:number}[]}
type Run = { modified_at?:number; split?:string; provenance?:Record<string,unknown>; id:string; protocol_id:string; algorithm:{type:string}; config:Record<string,unknown>; history:Row[]; artifact_path?:string; report:{best_epoch:number; test:{time_consistency?:Temporal; rollout:Row[]; per_feature:Record<string,Row>; per_horizon_feature?:Record<string,Record<string,Row>>}} }
function artifactPathFor(r:Run, source:string){
  if(source==="independent") return `artifacts/benchmarks/${r.id}.json`
  if(r.artifact_path) return `artifacts/${r.artifact_path}`
  if(r.id.startsWith("mwm-d-")) return `artifacts/experiments/${r.id.slice(6)}/dynamics`
  if(r.id.startsWith("mwm-o-")) return `artifacts/experiments/${r.id.slice(6)}/observation`
  return `artifacts/${r.id}`
}
const fmt=(v:unknown)=>typeof v==="number"&&Number.isFinite(v)?v.toPrecision(5):"—"
const colors=["#dc2626","#64748b","#0d9488","#2563eb","#9333ea","#0891b2"]
const featureLabel=(key:string)=>{
  const map:Record<string,string>={
    afp:"AFP",alt:"ALT",ast:"AST",tbil:"TBIL",albumin:"Albumin",inr:"INR",
    platelet:"Platelet",creatinine:"Creatinine",tumor_size_cm:"Tumor size",tumor_number:"Tumor number",
  }
  return map[key]??key
}
const improvementColor=(id:string,index:number)=>{
  const lower=id.toLowerCase()
  if(lower.includes("partial")) return "#64748b"
  if(lower.includes("full")) return "#16a34a"
  return colors[index%colors.length]
}
export default function DynamicsBenchmark({initialReports=[]}:{initialReports?:string[]}){
  const requested=[...new Set(initialReports.filter(Boolean))]
  const [source,setSource]=useState("training")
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
  const [deleting,setDeleting]=useState(false)
  const [deleteError,setDeleteError]=useState("")
  const all=[...(q.data??[])].sort((a,b)=>(b.modified_at??0)-(a.modified_at??0)||a.id.localeCompare(b.id))
  const groups=[...new Set(all.map(r=>r.protocol_id))]
  const target=all.find(r=>requested.includes(r.id))
  const missing=requested.filter(id=>!all.some(r=>r.id===id))
  const active=groups.includes(group)?group:(target?.protocol_id??groups[0])
  const crossGroup=source==="training"
  // Training reports: allow Baseline/Partial/Full across protocols.
  // Independent evaluation: keep strict same-protocol comparison.
  const available=crossGroup?all:all.filter(r=>r.protocol_id===active)
  const friendlyLabel=(id:string)=>{
    const lower=id.toLowerCase()
    if(lower.includes("baseline")) return "Baseline"
    if(lower.includes("partial")) return "Partial"
    if(lower.includes("full")) return "Full"
    return ""
  }
  const shortName=(r:Run)=>{
    const arch=String((r.config.encoder_config as {type?:string}|undefined)?.type??"Unknown")+" / "+r.algorithm.type+" / "+String((r.config.decoder_config as {type?:string}|undefined)?.type??"Unknown")
    const tag=friendlyLabel(r.id)
    return (tag?tag+" · ":"")+arch+" · "+r.id.slice(-8)
  }
  const defaultIds=()=>{
    const rank=(id:string)=>{
      const lower=id.toLowerCase()
      if(lower.includes("baseline")) return 0
      if(lower.includes("partial")) return 1
      if(lower.includes("full")) return 2
      return 9
    }
    const trio=[...available].filter(r=>rank(r.id)<9).sort((a,b)=>rank(a.id)-rank(b.id)||(b.modified_at??0)-(a.modified_at??0))
    const picked:string[]=[]
    for(const variant of [0,1,2]){
      const hit=trio.find(r=>rank(r.id)===variant&&!picked.includes(r.id))
      if(hit) picked.push(hit.id)
    }
    return picked.length?picked:available.map(v=>v.id)
  }
  const runs=available.filter(r=>(selection??defaultIds()).includes(r.id))
  const selectedProtocols=new Set(runs.map(r=>r.protocol_id)).size
  const epochs=[...new Set(runs.flatMap(r=>r.history.map(v=>Number(v.epoch))))].sort((a,b)=>a-b)
  const hs=[...new Set(runs.flatMap(r=>r.report.test.rollout.map(v=>Number(v.horizon))))].sort((a,b)=>a-b)
  const curves=epochs.map(epoch=>({epoch,...Object.fromEntries(runs.map(r=>[r.id,r.history.find(v=>v.epoch===epoch)?.[metric]]))}))
  const rollout=hs.map(h=>({h,...Object.fromEntries(runs.flatMap(r=>{const v=r.report.test.rollout.find(x=>x.horizon===h);return [[r.id,v?.mse],[r.id+" baseline",v?.baseline_mse]]}))}))
  const features=(r:Run)=>r.report.test.per_horizon_feature?.[horizon]??(horizon==="1"?r.report.test.per_feature:{})
  const keys=[...new Set(runs.flatMap(r=>Object.keys(features(r))))]
  const baselineRun=runs.find(r=>friendlyLabel(r.id)==="Baseline")
  const compareRuns=runs.filter(r=>r.id!==baselineRun?.id)
  const clinicalImprovement=baselineRun?keys.map(key=>{
    const base=features(baselineRun)[key]?.normalized_rmse
    const row:Record<string,string|number|null>={feature:featureLabel(key),featureKey:key}
    for(const r of compareRuns){
      const nrmse=features(r)[key]?.normalized_rmse
      const ok=typeof base==="number"&&base>0&&typeof nrmse==="number"&&Number.isFinite(nrmse)
      const gain=ok?((1-nrmse/base)*100):null
      row[r.id]=gain
      row[r.id+"_label"]=gain==null?"—":`${gain>=0?"+":""}${gain.toFixed(1)}%`
    }
    return row
  }):[]
  const meanNrmse=(r:Run,h:string)=>{
    const feats=Object.values(r.report.test.per_horizon_feature?.[h]??(h==="1"?r.report.test.per_feature:{}))
    const vals=feats.map(v=>v?.normalized_rmse).filter((v):v is number=>typeof v==="number"&&Number.isFinite(v))
    if(!vals.length) return null
    return vals.reduce((a,b)=>a+b,0)/vals.length
  }
  const validCount=(r:Run,h:string)=>{
    const feats=Object.values(r.report.test.per_horizon_feature?.[h]??(h==="1"?r.report.test.per_feature:{}))
    const counts=feats.map(v=>v?.count).filter((v):v is number=>typeof v==="number"&&Number.isFinite(v))
    if(!counts.length) return null
    return counts.reduce((a,b)=>a+b,0)
  }
  const clinicalNrmseCurve=[1,2,3,4,5].map(h=>({
    h,
    ...Object.fromEntries(runs.map(r=>[r.id, meanNrmse(r,String(h))])),
  }))
  const clinicalMaeByFeature=keys.map(k=>{
    const row:Record<string,string|number|null>={feature:featureLabel(k)}
    for(const r of runs){
      const cell=features(r)[k]
      row[r.id]=typeof cell?.mae==="number"&&Number.isFinite(cell.mae)?cell.mae:null
    }
    return row
  })
  const runSnapshot=(r:Run)=>{
    const best=r.history.find(v=>v.epoch===r.report.best_epoch)
    return {
      label:friendlyLabel(r.id)||shortName(r),
      valLatent:typeof best?.val_latent_loss==="number"?Number(best.val_latent_loss):null,
      valClinical:typeof best?.val_clinical_loss==="number"?Number(best.val_clinical_loss):null,
      evalMse:typeof r.report.test.rollout[0]?.mse==="number"?Number(r.report.test.rollout[0]?.mse):null,
      bestEpoch:r.report.best_epoch,
      clinicalLambda:typeof r.config.clinical_weight==="number"?Number(r.config.clinical_weight):null,
      clinicalHorizon:typeof r.config.clinical_horizon==="number"?Number(r.config.clinical_horizon):null,
      clinicalDecay:typeof r.config.clinical_decay==="number"?Number(r.config.clinical_decay):null,
      clinicalLossType:typeof r.config.clinical_loss_type==="string"?String(r.config.clinical_loss_type):null,
      selectionMetric:typeof r.config.selection_metric==="string"?String(r.config.selection_metric):null,
      timeLambda:typeof r.config.time_weight==="number"?Number(r.config.time_weight):null,
      nrmseT3:meanNrmse(r,"3"),
      nrmseT5:meanNrmse(r,"5"),
    }
  }
  const overallRows:[string, (s:ReturnType<typeof runSnapshot>)=>string|number|null][]=[
    ["Val latent loss", s=>s.valLatent==null?"—":fmt(s.valLatent)],
    ["Val clinical loss", s=>s.valClinical==null?"—":fmt(s.valClinical)],
    ["Evaluation latent MSE", s=>s.evalMse==null?"—":fmt(s.evalMse)],
    ["Mean clinical NRMSE T+3", s=>s.nrmseT3==null?"—":fmt(s.nrmseT3)],
    ["Mean clinical NRMSE T+5", s=>s.nrmseT5==null?"—":fmt(s.nrmseT5)],
    ["Best epoch", s=>s.bestEpoch??"—"],
    ["Clinical λ", s=>s.clinicalLambda==null?"—":fmt(s.clinicalLambda)],
    ["Clinical horizon", s=>s.clinicalHorizon==null?"—":s.clinicalHorizon],
    ["Clinical decay", s=>s.clinicalDecay==null?"—":fmt(s.clinicalDecay)],
    ["Clinical loss type", s=>s.clinicalLossType??"—"],
    ["Selection metric", s=>s.selectionMetric??"—"],
    ["Time λ", s=>s.timeLambda==null?"—":fmt(s.timeLambda)],
  ]
  const pctGain=(base:number|null, value:number|null)=>{
    if(base==null||value==null||!(base>0)||!Number.isFinite(value)) return null
    return (1-value/base)*100
  }
  const overallReduction=baselineRun?(()=>{
    const base=runSnapshot(baselineRun)
    const metrics:[string, keyof ReturnType<typeof runSnapshot>][]=[
      ["Val latent loss","valLatent"],
      ["Val clinical loss","valClinical"],
      ["Evaluation latent MSE","evalMse"],
    ]
    return metrics.map(([label,key])=>{
      const row:Record<string,string|number|null>={metric:label}
      for(const r of compareRuns){
        const snap=runSnapshot(r)
        const gain=pctGain(base[key] as number|null, snap[key] as number|null)
        row[r.id]=gain
        row[r.id+"_label"]=gain==null?"—":`${gain.toFixed(2)}%`
      }
      return row
    })
  })():[]
  const heat=runs.find(r=>r.id===heatRun)??runs[0]
  const heatKeys=Object.keys(heat?.report.test.per_feature??{})
  const temporal=runs.filter(r=>r.report.test.time_consistency)
  const days=[30,90,180]
  const temporalData=days.map(day=>({day,...Object.fromEntries(temporal.map(r=>[r.id,r.report.test.time_consistency?.scenarios.find(v=>v.days===day)?.mse]))}))
  async function deleteSelected(ids:string[], opts?:{includeObservation?:boolean}){
    setDeleting(true);setDeleteError("")
    try{
      const path=source==="independent"?"/api/v1/training/runs/benchmark/dynamics/delete":"/api/v1/training/runs/algorithms/dynamics/delete"
      const body=source==="independent"
        ?{ids}
        :{ids, include_observation:!!opts?.includeObservation}
      const res=await fetch(path,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)})
      if(!res.ok) throw new Error(await res.text())
      const result=await res.json() as {deleted?:string[]; count?:number}
      const removed=new Set(ids)
      setSelection(prev=>{
        if(prev===null) return null
        const next=prev.filter(id=>!removed.has(id))
        return next.length?next:null
      })
      await q.refetch()
      if(result.deleted?.length){
        window.alert(`Deleted ${result.count ?? result.deleted.length} artifact(s):\n• ${result.deleted.join("\n• ")}`)
      }
    }catch(e){setDeleteError(String(e))}
    finally{setDeleting(false)}
  }
  return <div className="space-y-4">
    <section className="panel p-4 space-y-3"><h2 className="text-lg font-semibold">Dynamics Benchmark</h2>
      <p className="text-xs muted">{source==="independent"?"Research only · Groups use evaluation content fingerprints and separate validation/test splits. Historical training data identity is not proven.":"Research only · Training reports use recorded paths and splits, not verified content hashes."} No automatic ranking. Prefer Clinical NRMSE / MAE over latent loss when comparing temporal variants.</p>
      <div className="space-y-2">
        <p className="text-xs font-medium text-foreground/80">Report source</p>
        <div role="group" aria-label="Report source" className="grid grid-cols-1 sm:grid-cols-2 gap-2 max-w-2xl">
          {([
            ["training","Training reports","Available right after training · fastest way to compare Baseline / Partial / Full"],
            ["independent","Independent evaluation","Dedicated benchmark jobs · use after Run Benchmark completes"],
          ] as const).map(([value,label,hint])=>(
            <button
              key={value}
              type="button"
              aria-pressed={source===value}
              className={"text-left rounded-lg border px-3 py-2.5 transition-colors "+(source===value?"border-foreground bg-muted":"border-border hover:bg-muted/40")}
              onClick={()=>{setSource(value);setGroup("");setSelection(null)}}
            >
              <span className="block text-sm font-medium">{label}</span>
              <span className="block text-[11px] muted mt-1 leading-snug">{hint}</span>
            </button>
          ))}
        </div>
      </div>
      {!!missing.length&&!q.isPending&&<p role="alert">Requested report{missing.length>1?"s":""} not found: {missing.join(", ")}</p>}
      {q.isPending&&<p>Loading…</p>}{q.error&&<p role="alert">{String(q.error)}</p>}
      {!q.isPending&&!all.length&&(
        <div className="rounded-md border border-dashed border-border px-4 py-6 text-sm muted">
          {source==="training"
            ? "No training dynamics reports yet. Finish dynamics training, or switch to Independent evaluation after running a benchmark."
            : "No independent reports yet. Open Run Benchmark, evaluate Dynamics checkpoints, then return here."}
        </div>
      )}
      {!crossGroup&&!!groups.length&&<select className="control" aria-label="Protocol group" value={active} onChange={e=>{setGroup(e.target.value);setSelection(null)}}>{groups.map(g=><option key={g} value={g}>{g.slice(0,12)} · {all.filter(r=>r.protocol_id===g).length} runs</option>)}</select>}
      {crossGroup&&(
        <p className="text-xs muted">
          Training-report compare allows Baseline / Partial / Full even when protocol hashes differ (each uses its own observation checkpoint).
        </p>
      )}
      <BenchmarkReportPicker
        items={all.map(r=>{
          const variant=friendlyLabel(r.id)
          const arch=String((r.config.encoder_config as {type?:string}|undefined)?.type??"Unknown")+" / "+r.algorithm.type+" / "+String((r.config.decoder_config as {type?:string}|undefined)?.type??"Unknown")
          return {
            id:r.id,
            group:r.protocol_id,
            variant:variant||"other",
            architecture:arch,
            artifactPath:artifactPathFor(r,source),
            dataset:String(r.config.data??"—").split("/").filter(Boolean).pop()??"—",
            split:r.split??"test",
            modified_at:r.modified_at,
            mse:r.report.test.rollout[0]?.mse,
          }
        })}
        active={active}
        selected={runs.map(r=>r.id)}
        onGroup={setGroup}
        onSelection={setSelection}
        onRefresh={()=>{void q.refetch()}}
        refreshing={q.isFetching}
        crossGroup={crossGroup}
        onDelete={deleteSelected}
        deleting={deleting}
        offerObservationDelete={source==="training"}
        deleteHint={source==="training"
          ? "Deletes local folders under artifacts/. File-tree mwm-o-* stay unless you confirm the second dialog."
          : "Permanently deletes independent report JSON files under artifacts/benchmarks/."}
      />
      {deleteError&&<p role="alert" className="text-sm text-red-500 break-words">{deleteError}</p>}
    </section>
    {!!runs.length&&<>
    {selectedProtocols>1&&<div className="rounded-md border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-xs text-amber-800 dark:text-amber-200">Comparing {runs.length} runs across {selectedProtocols} protocols. Focus on Clinical NRMSE / MAE; latent losses are not directly comparable across encoders.</div>}
    {source==="independent"&&<section className="panel p-4"><details><summary>Evaluation provenance</summary><pre className="text-xs whitespace-pre-wrap break-all">{JSON.stringify(runs.map(r=>({id:r.id,split:r.split,provenance:r.provenance})),null,2)}</pre></details></section>}
    <section className="panel p-4 space-y-4">
      <div>
        <h3 className="font-semibold text-lg">Overall comparison</h3>
        <p className="text-xs muted mt-1">Headline metrics for selected runs. Lower loss / MSE is better. Relative bars require a Baseline run in the selection.</p>
      </div>
      <div className="overflow-x-auto rounded-lg border border-border">
        <table className="w-full text-xs text-left">
          <thead className="bg-muted/40">
            <tr>
              <th className="p-3 font-medium">Metric</th>
              {runs.map(r=><th key={r.id} className="p-3 font-medium" title={r.id}>{friendlyLabel(r.id)||shortName(r)}</th>)}
            </tr>
          </thead>
          <tbody>
            {overallRows.map(([label,render])=>(
              <tr key={label} className="border-t border-border">
                <td className="p-3 text-muted-foreground">{label}</td>
                {runs.map(r=><td key={r.id} className="p-3 tabular-nums font-medium">{render(runSnapshot(r))}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="rounded-lg border border-border bg-muted/20 p-4 space-y-3">
        <div>
          <h4 className="font-semibold text-sm">Error reduction vs Baseline</h4>
          <p className="text-xs muted mt-1">Higher is better. Computed from validation latent / clinical loss and evaluation latent MSE.</p>
        </div>
        {!baselineRun&&<p className="text-sm muted">Select Baseline with Partial / Full to show relative reduction.</p>}
        {baselineRun&&!compareRuns.length&&<p className="text-sm muted">Add Partial or Full to compare against Baseline.</p>}
        {baselineRun&&!!compareRuns.length&&(
          <div className="grid gap-4">
            {overallReduction.map(row=>(
              <div key={String(row.metric)} className="space-y-1.5">
                <p className="text-xs font-medium text-foreground/80">{row.metric}</p>
                <ResponsiveContainer width="100%" height={56}>
                  <BarChart data={[row]} layout="vertical" margin={{left:0,right:56,top:4,bottom:4}}>
                    <XAxis type="number" hide domain={["auto","auto"]}/>
                    <YAxis type="category" dataKey="metric" hide/>
                    <ReferenceLine x={0} stroke="var(--muted-foreground)"/>
                    <Tooltip formatter={(value)=>typeof value==="number"?`${value.toFixed(2)}%`:"—"}/>
                    {compareRuns.map((r,i)=>(
                      <Bar key={r.id} dataKey={r.id} name={friendlyLabel(r.id)||shortName(r)} fill={improvementColor(r.id,i)} barSize={12} radius={[0,4,4,0]}>
                        <LabelList dataKey={r.id+"_label"} position="right" className="fill-foreground text-[10px]"/>
                      </Bar>
                    ))}
                  </BarChart>
                </ResponsiveContainer>
              </div>
            ))}
            <div className="flex flex-wrap gap-3 text-[11px] muted">
              {compareRuns.map((r,i)=>(
                <span key={r.id} className="inline-flex items-center gap-1.5">
                  <span className="inline-block size-2.5 rounded-sm" style={{background:improvementColor(r.id,i)}}/>
                  {friendlyLabel(r.id)||shortName(r)}
                </span>
              ))}
            </div>
          </div>
        )}
      </div>
    </section>
    {source==="training"&&<section className="panel p-4"><h3 className="font-semibold mb-3">Validation convergence</h3><select className="control" value={metric} onChange={e=>setMetric(e.target.value)}><option value="val_latent_loss">Latent loss</option><option value="val_clinical_loss">Clinical loss</option><option value="val_clinical_loss_h1">Clinical T+1</option><option value="val_clinical_loss_h3">Clinical T+3</option><option value="val_clinical_loss_h5">Clinical T+5</option></select><ResponsiveContainer width="100%" height={280}><LineChart data={curves}><CartesianGrid vertical={false}/><XAxis dataKey="epoch"/><YAxis/><Tooltip/><Legend/>{runs.map((r,i)=><Line key={r.id} dataKey={r.id} name={shortName(r)} stroke={colors[i%colors.length]} dot={false} connectNulls/>)}</LineChart></ResponsiveContainer></section>}
    <section className="panel p-4"><h3 className="font-semibold">Latent rollout · MSE</h3><ResponsiveContainer width="100%" height={300}><LineChart data={rollout}><CartesianGrid vertical={false}/><XAxis dataKey="h"/><YAxis/><Tooltip/><Legend/>{runs.flatMap((r,i)=>[<Line key={r.id} dataKey={r.id} name={shortName(r)} stroke={colors[i%colors.length]}/>,<Line key={r.id+" baseline"} dataKey={r.id+" baseline"} name={shortName(r)+" baseline"} stroke={colors[i%colors.length]} strokeDasharray="4 4"/>])}</LineChart></ResponsiveContainer></section>
    <section className="panel p-4 space-y-3">
      <div>
        <h3 className="font-semibold">Multi-step clinical NRMSE</h3>
        <p className="text-xs muted mt-1">Equal-weight mean across clinical features at each horizon. Missing horizons show as —, never 0.</p>
      </div>
      <ResponsiveContainer width="100%" height={300}>
        <LineChart data={clinicalNrmseCurve}>
          <CartesianGrid vertical={false}/>
          <XAxis dataKey="h" tickFormatter={(v)=>`T+${v}`}/>
          <YAxis/>
          <Tooltip formatter={(value)=>typeof value==="number"?fmt(value):"—"}/>
          <Legend/>
          {runs.map((r,i)=><Line key={r.id} dataKey={r.id} name={shortName(r)} stroke={colors[i%colors.length]} connectNulls dot/>)}
        </LineChart>
      </ResponsiveContainer>
      <div className="overflow-x-auto">
        <table className="w-full text-xs text-left">
          <thead><tr><th className="p-2">Horizon</th>{runs.map(r=><th key={r.id} className="p-2">{friendlyLabel(r.id)||shortName(r)}</th>)}</tr></thead>
          <tbody>
            {[1,2,3,4,5].map(h=>(
              <tr key={h} className="border-t border-border">
                <td className="p-2">T+{h}</td>
                {runs.map(r=><td key={r.id} className="p-2 tabular-nums">{fmt(meanNrmse(r,String(h)))} <span className="muted">· n={validCount(r,String(h))??"—"}</span></td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
    <section className="panel p-4 space-y-2 overflow-x-auto">
      <h3 className="font-semibold">Multi-step clinical MAE · T+{horizon}</h3>
      <p className="text-xs muted">Raw-unit MAE by feature. Do not average across features with different units.</p>
      <table className="w-full text-xs text-left">
        <thead><tr><th className="p-3">Feature</th>{runs.map(r=><th key={r.id} className="p-3">{friendlyLabel(r.id)||shortName(r)}</th>)}</tr></thead>
        <tbody>{clinicalMaeByFeature.map(row=><tr key={String(row.feature)} className="border-t border-border"><td className="p-3">{row.feature}</td>{runs.map(r=><td key={r.id} className="p-3 tabular-nums">{fmt(row[r.id])}</td>)}</tr>)}</tbody>
      </table>
    </section>
    <section className="panel p-4 overflow-x-auto">
      <h3 className="font-semibold mb-2">Loss / selection parameters</h3>
      <table className="w-full text-xs text-left">
        <thead><tr><th className="p-2">Run</th><th className="p-2">λ</th><th className="p-2">Horizon</th><th className="p-2">Decay</th><th className="p-2">Loss</th><th className="p-2">Selection</th><th className="p-2">Observation</th></tr></thead>
        <tbody>{runs.map(r=>{
          const s=runSnapshot(r)
          return <tr key={r.id} className="border-t border-border">
            <td className="p-2" title={r.id}>{friendlyLabel(r.id)||shortName(r)}</td>
            <td className="p-2">{s.clinicalLambda==null?"—":fmt(s.clinicalLambda)}</td>
            <td className="p-2">{s.clinicalHorizon??"—"}</td>
            <td className="p-2">{s.clinicalDecay==null?"—":fmt(s.clinicalDecay)}</td>
            <td className="p-2">{s.clinicalLossType??"—"}</td>
            <td className="p-2">{s.selectionMetric??"—"}</td>
            <td className="p-2 font-mono break-all">{typeof r.config.observation_checkpoint==="string"?String(r.config.observation_checkpoint):"—"}</td>
          </tr>
        })}</tbody>
      </table>
    </section>
    <section className="panel p-4 overflow-x-auto space-y-4">
      <div>
        <h3 className="font-semibold">Clinical metrics</h3>
        <p className="text-xs muted">Baseline column = decoded initial latent state, not last observed measurement. Missing metrics are not zero.</p>
        <select className="control mt-2" value={horizon} onChange={e=>setHorizon(e.target.value)}>{[1,2,3,4,5].map(h=><option key={h} value={h}>T+{h}</option>)}</select>
      </div>
      <table className="w-full text-xs text-left">
        <thead><tr><th className="p-3">Feature</th>{runs.map(r=><th key={r.id} title={r.id}>{shortName(r)} · NRMSE / MAE / baseline MAE</th>)}</tr></thead>
        <tbody>{keys.map(k=><tr key={k} className="border-t border-border"><td className="p-3">{k}</td>{runs.map(r=>{const v=features(r)[k];return <td key={r.id}>{fmt(v?.normalized_rmse)} / {fmt(v?.mae)} / {fmt(v?.baseline_mae)}</td>})}</tr>)}</tbody>
      </table>
      {!keys.length&&<p className="text-sm muted">No metrics recorded for this horizon.</p>}
      {!!keys.length&&(
        <div className="rounded-lg border border-border bg-muted/20 p-4 space-y-3">
          <div>
            <h4 className="font-semibold text-sm">Clinical prediction improvement vs Baseline</h4>
            <p className="text-xs muted mt-1">
              Single-step NRMSE reduction at T+{horizon}. Positive = better than Baseline (lower NRMSE). Requires a Baseline run in the selection.
            </p>
          </div>
          {!baselineRun&&<p className="text-sm muted">Select Baseline together with Partial / Full to show this chart.</p>}
          {baselineRun&&!compareRuns.length&&<p className="text-sm muted">Add Partial or Full to compare against Baseline.</p>}
          {baselineRun&&!!compareRuns.length&&(
            <ResponsiveContainer width="100%" height={Math.max(280, clinicalImprovement.length*36)}>
              <BarChart data={clinicalImprovement} layout="vertical" margin={{left:8,right:48,top:8,bottom:8}}>
                <CartesianGrid horizontal={false} stroke="var(--border)"/>
                <XAxis type="number" unit="%" tickFormatter={(v)=>`${v}`} domain={["auto","auto"]}/>
                <YAxis type="category" dataKey="feature" width={88} tick={{fontSize:11}}/>
                <ReferenceLine x={0} stroke="var(--muted-foreground)"/>
                <Tooltip formatter={(value)=>typeof value==="number"?`${value.toFixed(1)}%`:"—"}/>
                <Legend/>
                {compareRuns.map((r,i)=>(
                  <Bar key={r.id} dataKey={r.id} name={friendlyLabel(r.id)||shortName(r)} fill={improvementColor(r.id,i)} radius={[0,3,3,0]} barSize={10}>
                    <LabelList dataKey={r.id+"_label"} position="right" className="fill-foreground text-[10px]"/>
                  </Bar>
                ))}
              </BarChart>
            </ResponsiveContainer>
          )}
        </div>
      )}
    </section>
    <section className="panel p-4 space-y-3 overflow-x-auto"><h3 className="font-semibold">Temporal Benchmark · Time consistency</h3><p className="text-xs muted">Fixed action, no new observations. Direct versus three substeps. Low consistency error alone does not establish forecast accuracy.</p>{!temporal.length?<p>Run the updated independent benchmark to generate temporal metrics.</p>:<><table className="w-full text-xs text-left"><thead><tr>{["Run","Zero-time MSE","Origins","Substeps","30d","90d","180d"].map(k=><th key={k} className="p-2">{k}</th>)}</tr></thead><tbody>{temporal.map(r=>{const t=r.report.test.time_consistency;return <tr key={r.id} className="border-t border-border"><td className="p-2" title={r.id}>{shortName(r)}</td><td>{fmt(t?.zero_time_mse)}</td><td>{t?.origins}</td><td>{t?.substeps}</td>{days.map(d=><td key={d}>{fmt(t?.scenarios.find(v=>v.days===d)?.mse)}</td>)}</tr>})}</tbody></table><ResponsiveContainer width="100%" height={260}><LineChart data={temporalData}><CartesianGrid vertical={false}/><XAxis dataKey="day" unit="d"/><YAxis/><Tooltip/><Legend/>{temporal.map((r,i)=><Line key={r.id} dataKey={r.id} name={shortName(r)} stroke={colors[i%colors.length]}/>)}</LineChart></ResponsiveContainer></>}</section>
    <section className="panel p-4 space-y-3 overflow-x-auto">
      <h3 className="font-semibold">Clinical persistence · MAE improvement</h3>
      <p className="text-xs muted">Paired samples only. Green: improvement. Red: deterioration. Gray: unavailable or zero baseline error.</p>
      <select className="control" value={heat?.id??""} onChange={e=>setHeatRun(e.target.value)}>{runs.map(r=><option key={r.id} value={r.id}>{shortName(r)}</option>)}</select>
      <table className="w-full text-xs border-separate border-spacing-1"><thead><tr><th className="text-left">Feature</th>{[1,2,3,4,5].map(h=><th key={h}>T+{h}</th>)}</tr></thead><tbody>{heatKeys.map(k=><tr key={k}><th className="text-left p-2">{k}</th>{[1,2,3,4,5].map(h=>{const cell=heat?.report.test.per_horizon_feature?.[String(h)]?.[k]??(h===1?heat?.report.test.per_feature[k]:undefined);const v=cell?.persistence_mae_improvement;const ok=typeof v==="number"&&Number.isFinite(v);return <td key={h} className="rounded p-3 text-center tabular-nums bg-muted" style={ok?{backgroundColor:"rgba("+(v>=0?"22,163,74":"220,38,38")+","+(0.1+0.55*Math.min(1,Math.abs(v)))+")"}:undefined} title={"Paired count: "+fmt(cell?.persistence_count)+" · Model MAE: "+fmt(cell?.paired_model_mae)+" · Baseline MAE: "+fmt(cell?.persistence_mae)}>{ok?(v*100).toFixed(1)+"%":"—"}</td>})}</tr>)}</tbody></table>
    </section>
    </>}
  </div>
}
