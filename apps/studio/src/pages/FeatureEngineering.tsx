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
    <div><h1 className="text-2xl font-semibold">Feature Engineering</h1><p className="text-sm text-muted-foreground">Feature Engineering · Training-set diagnosis · Read-only analysis</p></div>
    <div className="flex flex-wrap items-center gap-3">
      <select className="rounded border bg-background p-2 text-sm" value={active} onChange={e=>{setDataset(e.target.value);setFeature("")}}>
        {!active && <option value="">Select a compiled dataset</option>}
        {files.data?.datasets.map(n=><option key={n}>{n}</option>)}
      </select>
      <button className="rounded border px-3 py-2 text-sm" disabled={!active||report.isFetching} onClick={()=>report.refetch()}>Re-analyze</button>
    </div>
    {files.isError && <p>Failed to load dataset list.</p>}
    {!active && !files.isLoading && !files.isError && <p>Compile a training dataset into artifacts/datasets/ first.</p>}
    {report.isFetching && <p>Analyzing training set…</p>}
    {report.isError && <p>Analysis failed: {String(report.error)}</p>}
    {active && <TemporalFeatures key={active} dataset={active}/>}
    {active && <Importance key={active} dataset={active}/>}
    {d && <>
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-5">
        {Object.entries({"Training patients":d.patients,"Visits":d.visits,"Features":d.keys.length,"State transitions":d.transitions,"Mean gap (days)":fmt(d.mean_gap_days)}).map(([k,v])=><div key={k} className="rounded-lg border p-4"><div className="text-xs text-muted-foreground">{k}</div><div className="mt-2 text-2xl font-semibold tabular-nums">{v.toLocaleString()}</div></div>)}
      </div>
      <section className="rounded-lg border p-4"><h2 className="mb-3 font-medium">Feature quality · before / after normalization</h2><div className="overflow-auto"><table className="w-full whitespace-nowrap text-left text-xs"><thead><tr>{["Feature","Observed","Missing rate","Valid rate","Mean","Std","Median","IQR outlier rate","Normalized mean","Normalized std"].map(k=><th key={k} className="p-2">{k}</th>)}</tr></thead><tbody>{d.features.map(f=><tr key={f.feature} className="border-t"><td className="p-2"><button className="underline" onClick={()=>setFeature(f.feature)}>{f.feature}</button></td>{[f.observed,pct(f.missing_rate),pct(1-f.missing_rate),fmt(f.mean),fmt(f.std),fmt(f.median),pct(f.outlier_rate),fmt(f.normalized_mean),fmt(f.normalized_std)].map((v,i)=><td key={i} className="p-2 tabular-nums">{v}</td>)}</tr>)}</tbody></table></div><p className="mt-2 text-xs text-muted-foreground">IQR outliers are for review only; clinical extremes are not auto-removed.</p></section>
      <section className="rounded-lg border p-4"><h2 className="font-medium">Feature distribution</h2><select className="my-3 rounded border bg-background p-2 text-sm" value={selected?.feature??""} onChange={e=>setFeature(e.target.value)}>{d.keys.map(k=><option key={k}>{k}</option>)}</select><div className="h-56"><ResponsiveContainer width="100%" height="100%"><BarChart data={selected?.histogram.map(b=>({...b,label:fmt(b.low)}))??[]}><XAxis dataKey="label"/><YAxis/><Tooltip/><Bar dataKey="count" fill="#64748b"/></BarChart></ResponsiveContainer></div></section>
      <section className="rounded-lg border p-4"><h2 className="mb-3 font-medium">Pearson correlation</h2><div className="overflow-auto"><table className="text-xs"><thead><tr><th/>{d.keys.map(k=><th key={k} className="p-2">{k}</th>)}</tr></thead><tbody>{d.correlation.map((row,i)=><tr key={d.keys[i]}><th className="p-2 text-left">{d.keys[i]}</th>{row.map((v,j)=><td key={j} className="p-2 text-center tabular-nums" style={{backgroundColor:v==null?undefined:v>=0?"rgba(37,99,235,"+(Math.abs(v)*.35)+")":"rgba(220,38,38,"+(Math.abs(v)*.35)+")"}}>{v==null?"—":v.toFixed(2)}</td>)}</tr>)}</tbody></table></div></section>
      <section className="rounded-lg border p-4"><h2 className="mb-3 font-medium">Temporal feature diagnosis</h2><p className="mb-3 text-xs text-muted-foreground">Adjacent-visit correlation is not model feature importance; mean daily change only uses pairs where both observations are valid.</p><table className="w-full text-left text-sm"><thead><tr><th>Feature</th><th>Adjacent-visit correlation</th><th>Mean change per day</th></tr></thead><tbody>{d.features.map(f=><tr className="border-t" key={f.feature}><td className="py-2">{f.feature}</td><td>{fmt(f.lag_correlation)}</td><td>{fmt(f.mean_change_per_day)}</td></tr>)}</tbody></table></section>
    </>}
  </div>
}


type ImportanceReport = {patients:number; baseline_mse:number; targets:number; horizon_visits:number; ig_completeness_error:number; rows:{feature:string;permutation_delta:number;permutation_std:number;changed:number;ig_abs:number}[];heatmap:number[][]}
type MIReport = {keys:string[];horizon_visits:number;rows:{feature:string;mi:(number|null)[];counts:number[]}[]}
function Importance({dataset}:{dataset:string}) {
  const [checkpoint,setCheckpoint]=useState("")
  const [horizon,setHorizon]=useState(1)
  const [limit,setLimit]=useState(64)
  const files=useQuery({queryKey:["feature-checkpoints"],queryFn:()=>get<{checkpoints:string[]}>("/api/v1/features/checkpoints")})
  const params="dataset="+encodeURIComponent(dataset)+"&horizon="+horizon
  const result=useQuery({queryKey:["importance",dataset,checkpoint,horizon,limit],queryFn:()=>get<ImportanceReport>("/api/v1/features/importance?"+params+"&checkpoint="+encodeURIComponent(checkpoint)+"&limit="+limit),enabled:false,retry:false})
  const mi=useQuery({queryKey:["mi",dataset,horizon],queryFn:()=>get<MIReport>("/api/v1/features/mutual-information?"+params),enabled:false,retry:false})
  const d=result.data
  const busy=result.isFetching||mi.isFetching
  const max=Math.max(1e-12,...(d?.heatmap.flat()??[]))
  return <section className="space-y-4 rounded-lg border p-4">
    <h2 className="font-medium">Model feature importance · FE-005</h2>
    <p className="text-xs text-muted-foreground">Permutation and integrated gradients use the validation set with fixed future clinical targets; mutual information uses the training set only. Prediction horizon is visit count, not a fixed number of days.</p>
    <div className="flex flex-wrap gap-2">
      <select disabled={busy} className="max-w-full rounded border bg-background p-2 text-sm" value={checkpoint} onChange={e=>setCheckpoint(e.target.value)}><option value="">Select dynamics checkpoint</option>{files.data?.checkpoints.map(p=><option key={p}>{p}</option>)}</select>
      <select disabled={busy} className="rounded border bg-background p-2 text-sm" value={horizon} onChange={e=>setHorizon(Number(e.target.value))}>{[1,2,3,4,5].map(h=><option key={h} value={h}>Future {h} visit{h===1?"":"s"}</option>)}</select>
      <select disabled={busy} className="rounded border bg-background p-2 text-sm" value={limit} onChange={e=>setLimit(Number(e.target.value))}>{[16,32,64,128].map(n=><option key={n} value={n}>{n} patients</option>)}</select>
      <button disabled={!checkpoint||busy} className="rounded border px-3 py-2 text-sm disabled:opacity-40" onClick={()=>result.refetch()}>Run model attribution</button>
      <button disabled={busy} className="rounded border px-3 py-2 text-sm disabled:opacity-40" onClick={()=>mi.refetch()}>Compute mutual information</button>
    </div>
    {busy && <p className="text-sm">Running CPU analysis, please wait…</p>}
    {files.isError && <p>Failed to load model list</p>}
    {(result.isError||mi.isError)&&<p className="text-sm">Analysis failed: {String(result.error||mi.error)}</p>}
    {d&&<>
      <p className="text-sm">Validation patients {d.patients} · Baseline MSE {fmt(d.baseline_mse)} · Valid targets {d.targets} · IG completeness error {fmt(d.ig_completeness_error)}</p>
      <h3 className="text-sm font-medium">Permutation importance (MSE delta; negative values kept)</h3>
      <div className="h-72"><ResponsiveContainer width="100%" height="100%"><BarChart data={[...d.rows].sort((a,b)=>b.permutation_delta-a.permutation_delta)}><XAxis dataKey="feature" interval={0} angle={-25} height={65} textAnchor="end"/><YAxis/><Tooltip/><Bar dataKey="permutation_delta" fill="#64748b"/></BarChart></ResponsiveContainer></div>
      <div className="overflow-auto"><table className="w-full text-left text-xs"><thead><tr>{["Feature","MSE delta","Repeat std","Times changed","IG abs contribution"].map(k=><th key={k}>{k}</th>)}</tr></thead><tbody>{[...d.rows].sort((a,b)=>b.permutation_delta-a.permutation_delta).map(f=><tr key={f.feature} className="border-t"><td className="py-2">{f.feature}</td><td>{fmt(f.permutation_delta)}</td><td>{fmt(f.permutation_std)}</td><td>{f.changed}</td><td>{fmt(f.ig_abs)}</td></tr>)}</tbody></table></div>
      <h3 className="text-sm font-medium">Integrated gradients · visit-position heatmap</h3>
      <div className="overflow-auto"><table className="text-xs"><thead><tr><th/>{d.heatmap[0]?.map((_,j)=><th key={j} className="p-1">V{j+1}</th>)}</tr></thead><tbody>{d.heatmap.map((row,i)=><tr key={i}><th className="p-1 text-left">{d.rows[i].feature}</th>{row.map((v,j)=><td key={j} title={fmt(v)} className="min-w-5 p-2" style={{backgroundColor:"rgba(37,99,235,"+(v/max*.85)+")"}}/>)}</tr>)}</tbody></table></div>
    </>}
    {mi.data&&<><h3 className="text-sm font-medium">Training-set mutual information matrix (nats)</h3><div className="overflow-auto"><table className="text-xs"><thead><tr><th>Input / future target</th>{mi.data.keys.map(k=><th key={k} className="p-2">{k}</th>)}</tr></thead><tbody>{mi.data.rows.map(r=><tr key={r.feature}><th className="p-2 text-left">{r.feature}</th>{r.mi.map((v,j)=><td key={j} title={"Valid pairs "+r.counts[j]} className="p-2" style={{backgroundColor:v==null?undefined:"rgba(37,99,235,"+Math.min(.65,v/3)+")"}}>{fmt(v)}</td>)}</tr>)}</tbody></table></div></>}
    <p className="text-xs text-muted-foreground">Attribution is not clinical causation; low importance does not mean a feature can be deleted.</p>
  </section>
}


function TemporalFeatures({dataset}:{dataset:string}) {
  const [window,setWindow]=useState(3)
  const q=useQuery({queryKey:["temporal",dataset,window],queryFn:()=>get<{visits:number;rows:{feature:string;count:number;coverage:number;mean:number|null;std:number|null}[]}>("/api/v1/features/temporal?dataset="+encodeURIComponent(dataset)+"&window="+window),enabled:false,retry:false})
  return <section className="space-y-3 rounded-lg border p-4">
    <h2 className="font-medium">Temporal feature construction · FE-007</h2>
    <p className="text-xs text-muted-foreground">Current and historical observations only; training-set diagnosis. Window is visit count.</p>
    <div className="flex gap-2"><select disabled={q.isFetching} className="rounded border bg-background p-2" value={window} onChange={e=>setWindow(Number(e.target.value))}>{[2,3,5,8,12].map(n=><option key={n} value={n}>{n} visits</option>)}</select><button disabled={q.isFetching} className="rounded border px-3" onClick={()=>q.refetch()}>Compute temporal features</button></div>
    {q.isFetching&&<p>Computing…</p>}{q.isError&&<p>Failed: {String(q.error)}</p>}
    {q.data&&<><p className="text-sm">Candidate features {q.data.rows.length} · training visits {q.data.visits.toLocaleString()}</p><div className="max-h-96 overflow-auto"><table className="w-full text-left text-xs"><thead><tr>{["Feature","Count","Coverage","Mean","Std"].map(k=><th key={k} className="p-2">{k}</th>)}</tr></thead><tbody>{q.data.rows.map(r=><tr key={r.feature} className="border-t"><td className="p-2">{r.feature}</td><td>{r.count}</td><td>{pct(r.coverage)}</td><td>{fmt(r.mean)}</td><td>{fmt(r.std)}</td></tr>)}</tbody></table></div></>}
  </section>
}
