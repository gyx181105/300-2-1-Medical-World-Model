import { LineChart, Line, XAxis, YAxis, Tooltip, Legend, ResponsiveContainer, ReferenceLine } from "recharts"
import type { Evaluation } from "../types/trading"

type Interval = {picp:number;mpiw:number;ace:number}
type Metrics = {count:number;mse:number;nll:number;crps:number;intervals:Record<string,Interval>}
type Horizon = Metrics & {horizon:number;per_feature?:Record<string,Metrics>}
type Report = {overall?:Metrics;rollout?:Horizon[]}
const fmt = (v:number|undefined) => v == null ? "—" : v.toFixed(4)
const pct = (v:number|undefined) => v == null ? "—" : (100*v).toFixed(2)+"%"
export default function UncertaintyEvaluation({evaluation}:{evaluation:Evaluation}) {
  const report = evaluation.test as unknown as Report
  const rows = report.rollout ?? []
  const overall = report.overall
  const data = rows.map(r=>({step:r.horizon,coverage:r.intervals?.["90"]?.picp == null ? null : 100*r.intervals["90"].picp,width:r.intervals?.["90"]?.mpiw}))
  const features = Object.keys(rows[0]?.per_feature ?? {})
  return <section className="panel p-5 space-y-5">
    <h2 className="text-sm font-semibold">Uncertainty Evaluation · MWM-U</h2>
    <p className="text-xs muted">未经校准 · 历史合成测试集 · 标准化空间 · 边际覆盖率</p>
    <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">{[["NLL",fmt(overall?.nll)],["CRPS",fmt(overall?.crps)],["90% Coverage",pct(overall?.intervals?.["90"]?.picp)],["90% Width",fmt(overall?.intervals?.["90"]?.mpiw)]].map(([k,v])=><div key={k} className="panel p-3"><div className="text-xs muted">{k}</div><div className="text-xl font-semibold">{v}</div></div>)}</div>
    <ResponsiveContainer width="100%" height={240}><LineChart data={data}><XAxis dataKey="step"/><YAxis domain={[0,100]}/><Tooltip/><Legend/><ReferenceLine y={90} stroke="#888" strokeDasharray="4 4"/><Line dataKey="coverage" name="90% PI coverage (%)" stroke="#0d9488"/></LineChart></ResponsiveContainer>
    <ResponsiveContainer width="100%" height={200}><LineChart data={data}><XAxis dataKey="step"/><YAxis/><Tooltip/><Line dataKey="width" name="90% PI width" stroke="#dc2626"/></LineChart></ResponsiveContainer>
    <div className="overflow-x-auto"><table className="w-full text-xs text-left"><thead><tr>{["Step","Count","MSE","NLL","CRPS","80% PI","90% PI","95% PI","Width 90%"].map(k=><th className="p-2" key={k}>{k}</th>)}</tr></thead><tbody>{rows.map(r=><tr className="border-t border-border" key={r.horizon}><td className="p-2">T+{r.horizon}</td><td>{r.count}</td><td>{fmt(r.mse)}</td><td>{fmt(r.nll)}</td><td>{fmt(r.crps)}</td>{["80","90","95"].map(l=><td key={l}>{pct(r.intervals?.[l]?.picp)}</td>)}<td>{fmt(r.intervals?.["90"]?.mpiw)}</td></tr>)}</tbody></table></div>
    <h3 className="text-sm font-medium">90% Coverage Matrix</h3>
    <div className="overflow-x-auto"><table className="w-full text-xs"><thead><tr><th>Step</th>{features.map(f=><th className="p-2" key={f}>{f}</th>)}</tr></thead><tbody>{rows.map(r=><tr key={r.horizon}><td>T+{r.horizon}</td>{features.map(f=>{const v=r.per_feature?.[f]?.intervals?.["90"]?.picp;return <td key={f} className="p-2 text-center" style={{background:v==null?undefined:Math.abs(v-.9)>.1?"#dc262620":"#0d948820"}}>{pct(v)}</td>})}</tr>)}</tbody></table></div>
  </section>
}
