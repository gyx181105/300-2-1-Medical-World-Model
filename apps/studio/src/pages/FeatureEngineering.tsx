import { useState } from "react"
import { useQuery } from "@tanstack/react-query"
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer } from "recharts"

type Feature = { feature: string; observed: number; missing_rate: number; mean: number|null; std: number|null; median: number|null; outlier_rate: number|null; normalized_mean: number|null; normalized_std: number|null; lag_correlation: number|null; mean_change_per_day: number|null; histogram: {low:number;high:number;count:number}[] }
type Report = { patients:number; visits:number; transitions:number; mean_gap_days:number|null; features:Feature[]; keys:string[]; correlation:(number|null)[][] }
const fmt = (v:number|null|undefined) => v == null ? "—" : v.toPrecision(4)
const pct = (v:number|null) => v == null ? "—" : (100*v).toFixed(2)+"%"
async function get<T>(url:string):Promise<T> {
  const res = await fetch(url)
  if (!res.ok) throw new Error("API "+res.status)
  return res.json()
}
export default function FeatureEngineering() {
  const [dataset,setDataset] = useState("")
  const [feature,setFeature] = useState("")
  const files = useQuery({queryKey:["feature-datasets"],queryFn:()=>get<{datasets:string[]}>("/api/v1/features/datasets")})
  const active = dataset || files.data?.datasets[0] || ""
  const report = useQuery({queryKey:["feature-analysis",active],queryFn:()=>get<Report>("/api/v1/features/analysis?dataset="+encodeURIComponent(active)),enabled:!!active,staleTime:Infinity})
  const d = report.data
  const selected = d?.features.find(f=>f.feature===feature) ?? d?.features[0]
  return <div className="space-y-5">
    <div><h1 className="text-2xl font-semibold">特征工程</h1><p className="text-sm text-muted-foreground">Feature Engineering · 训练集诊断 · 只读分析</p></div>
    <div className="flex flex-wrap items-center gap-3">
      <select className="rounded border bg-background p-2 text-sm" value={active} onChange={e=>{setDataset(e.target.value);setFeature("")}}>
        {!active && <option value="">请选择编译数据集</option>}
        {files.data?.datasets.map(n=><option key={n}>{n}</option>)}
      </select>
      <button className="rounded border px-3 py-2 text-sm" disabled={!active||report.isFetching} onClick={()=>report.refetch()}>重新分析</button>
    </div>
    {files.isError && <p>数据集列表读取失败。</p>}
    {!active && !files.isLoading && !files.isError && <p>请先将训练数据集编译到 artifacts/datasets/。</p>}
    {report.isFetching && <p>正在分析训练集…</p>}
    {report.isError && <p>分析失败：{String(report.error)}</p>}
    {d && <>
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-5">
        {Object.entries({"训练患者":d.patients,"访视":d.visits,"特征":d.keys.length,"状态转移":d.transitions,"平均间隔(天)":fmt(d.mean_gap_days)}).map(([k,v])=><div key={k} className="rounded-lg border p-4"><div className="text-xs text-muted-foreground">{k}</div><div className="mt-2 text-2xl font-semibold tabular-nums">{v.toLocaleString()}</div></div>)}
      </div>
      <section className="rounded-lg border p-4"><h2 className="mb-3 font-medium">特征质量与标准化前后对比</h2><div className="overflow-auto"><table className="w-full whitespace-nowrap text-left text-xs"><thead><tr>{["特征","有效数","缺失率","有效率","均值","标准差","中位数","IQR异常率","标准化均值","标准化标准差"].map(k=><th key={k} className="p-2">{k}</th>)}</tr></thead><tbody>{d.features.map(f=><tr key={f.feature} className="border-t"><td className="p-2"><button className="underline" onClick={()=>setFeature(f.feature)}>{f.feature}</button></td>{[f.observed,pct(f.missing_rate),pct(1-f.missing_rate),fmt(f.mean),fmt(f.std),fmt(f.median),pct(f.outlier_rate),fmt(f.normalized_mean),fmt(f.normalized_std)].map((v,i)=><td key={i} className="p-2 tabular-nums">{v}</td>)}</tr>)}</tbody></table></div><p className="mt-2 text-xs text-muted-foreground">IQR 异常仅供审查，不自动删除临床极端值。</p></section>
      <section className="rounded-lg border p-4"><h2 className="font-medium">特征分布</h2><select className="my-3 rounded border bg-background p-2 text-sm" value={selected?.feature??""} onChange={e=>setFeature(e.target.value)}>{d.keys.map(k=><option key={k}>{k}</option>)}</select><div className="h-56"><ResponsiveContainer width="100%" height="100%"><BarChart data={selected?.histogram.map(b=>({...b,label:fmt(b.low)}))??[]}><XAxis dataKey="label"/><YAxis/><Tooltip/><Bar dataKey="count" fill="#64748b"/></BarChart></ResponsiveContainer></div></section>
      <section className="rounded-lg border p-4"><h2 className="mb-3 font-medium">Pearson 相关性</h2><div className="overflow-auto"><table className="text-xs"><thead><tr><th/>{d.keys.map(k=><th key={k} className="p-2">{k}</th>)}</tr></thead><tbody>{d.correlation.map((row,i)=><tr key={d.keys[i]}><th className="p-2 text-left">{d.keys[i]}</th>{row.map((v,j)=><td key={j} className="p-2 text-center tabular-nums" style={{backgroundColor:v==null?undefined:v>=0?"rgba(37,99,235,"+(Math.abs(v)*.35)+")":"rgba(220,38,38,"+(Math.abs(v)*.35)+")"}}>{v==null?"—":v.toFixed(2)}</td>)}</tr>)}</tbody></table></div></section>
      <section className="rounded-lg border p-4"><h2 className="mb-3 font-medium">时间特征诊断</h2><p className="mb-3 text-xs text-muted-foreground">相邻访视相关性不是模型特征重要性；日均变化仅统计两次均有效的观测。</p><table className="w-full text-left text-sm"><thead><tr><th>特征</th><th>相邻访视相关性</th><th>平均每日变化</th></tr></thead><tbody>{d.features.map(f=><tr className="border-t" key={f.feature}><td className="py-2">{f.feature}</td><td>{fmt(f.lag_correlation)}</td><td>{fmt(f.mean_change_per_day)}</td></tr>)}</tbody></table></section>
    </>}
  </div>
}
