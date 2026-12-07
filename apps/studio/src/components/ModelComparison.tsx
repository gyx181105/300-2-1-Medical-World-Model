import { useQueries } from "@tanstack/react-query"
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from "recharts"
import { fetchRun } from "../lib/api"
import type { TrainingRun } from "../types/trading"

export default function ModelComparison({runs}:{runs:TrainingRun[]}) {
  const candidates = runs.filter(r => r.status === "completed" && ["MWM-P","MWM-J"].includes(r.model) && !r.id.includes("smoke"))
  const queries = useQueries({queries:candidates.map(r=>({queryKey:["training-run",r.id],queryFn:()=>fetchRun(r.id)}))})
  const models = queries.flatMap(q=>q.data?.evaluation?.test.rollout?.length ? [q.data] : [])
  const horizons = [...new Set(models.flatMap(m=>m.evaluation!.test.rollout!.map(x=>x.horizon)))].sort((a,b)=>a-b)
  const colors = ["#64748b","#0d9488","#dc2626","#6366f1","#d97706"]
  const data = horizons.map(h=>({horizon:h,...Object.fromEntries(models.map(m=>[m.id,m.evaluation!.test.rollout!.find(x=>x.horizon===h)?.mse]))}))
  return <section className="panel p-5 space-y-4">
    <h2 className="text-sm font-semibold">Model Comparison · Clinical Forecast</h2>
    <p className="text-xs muted">标准化临床 MSE · 仅供科研对照。当前接口无法验证患者划分及标准化参数完全一致；请核对实验配置，不作为自动排名依据。</p>
    {queries.some(q=>q.isError)&&<p className="text-xs text-red-500">部分实验读取失败。</p>}
    {queries.some(q=>q.isPending)&&<p className="text-xs muted">正在读取实验...</p>}
    {models.length<2?<p className="text-xs muted">至少需要两个已完成的临床预测实验。</p>:<>
      <ResponsiveContainer width="100%" height={300}><LineChart data={data}><CartesianGrid stroke="var(--border)" vertical={false}/><XAxis dataKey="horizon"/><YAxis/><Tooltip/><Legend/>{models.map((m,i)=><Line key={m.id} dataKey={m.id} name={m.id} stroke={colors[i%colors.length]} connectNulls={false}/>)}</LineChart></ResponsiveContainer>
      <div className="overflow-x-auto"><table className="w-full text-xs text-left"><thead><tr><th className="p-3">Experiment</th>{horizons.map(h=><th key={h} className="p-3">T+{h}</th>)}<th className="p-3">Above baseline</th></tr></thead><tbody>{models.map(m=>{const rollout=m.evaluation!.test.rollout!;return <tr key={m.id} className="border-t border-border"><td className="p-3">{m.id}</td>{horizons.map(h=>{const x=rollout.find(x=>x.horizon===h);return <td key={h} className="p-3">{x?.mse.toFixed(6)??"—"}<div className="muted">n={x?.count??"—"}</div><div className="muted">base {x?.baseline_mse.toFixed(6)??"—"}</div></td>})}<td className="p-3">{rollout.filter(x=>x.mse<x.baseline_mse).length}/{rollout.length}</td></tr>})}</tbody></table></div>
    </>}
  </section>
}
