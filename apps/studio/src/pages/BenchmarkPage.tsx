import { useState } from "react"
import { useQuery, useQueries } from "@tanstack/react-query"
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from "recharts"
import { fetchRuns, fetchRun, fetchHistory } from "../lib/api"

type Metric = { horizon: number; mse: number; baseline_mse: number; count?: number }
type Feature = { normalized_rmse: number; mae: number }
const colors = ["#dc2626","#2563eb","#0d9488","#9333ea","#d97706"]
const fmt = (n: number | null | undefined) => typeof n === "number" && Number.isFinite(n) ? n.toFixed(6) : "—"

export default function BenchmarkPage() {
  const runs = useQuery({queryKey:["benchmark-runs"],queryFn:fetchRuns,refetchInterval:10000})
  const available = (runs.data ?? []).filter(r=>r.model==="MWM-P" && r.status==="completed")
  const [selection,setSelection] = useState<string[] | null>(null)
  const ids = (selection ?? available.map(r=>r.id).slice(0,5)).filter(id=>available.some(r=>r.id===id))
  const details = useQueries({queries:ids.map(id=>({queryKey:["benchmark-detail",id],queryFn:()=>fetchRun(id)}))})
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
    <header><h1 className="text-2xl font-semibold tracking-tight">Benchmark Center</h1><p className="text-xs text-muted-foreground mt-1">MWM-P · Experiment comparison · Research only</p></header>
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
  </div>
}
