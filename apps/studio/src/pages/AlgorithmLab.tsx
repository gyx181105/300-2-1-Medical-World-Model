import StateEvolution from "../components/StateEvolution"
import AlgorithmJobs from "../components/AlgorithmJobs"
import { useState } from "react"
import { useQuery } from "@tanstack/react-query"
import { LineChart, Line, XAxis, YAxis, Tooltip, Legend, ResponsiveContainer, CartesianGrid } from "recharts"

type Metric = { horizon: number; mse: number; baseline_mse: number }
type Run = {
  id: string; protocol_id: string; control_id: string; config_id: string; controls: Record<string, unknown>
  algorithm: { type: string; gate?: string; tau_days?: number; step_days?: number }
  config: { clinical_weight?: number; time_weight?: number; parameters?: number; seed?: number; observation_checkpoint?: string; data?: string; epochs?: number; batch_size?: number; lr?: number; patience?: number; rollout_steps?: number; device?: string }
  history: { epoch: number; train_loss: number; val_loss: number; train_supervised_loss?: number; train_time_loss?: number; train_clinical_loss?: number }[]
  report: { best_epoch?: number; test: { mse?: number; rollout?: Metric[]; per_feature?: Record<string, { normalized_rmse?: number; mae?: number; rmse?: number; baseline_mae?: number; mae_improvement?: number; bias?: number; r2?: number; count?: number }> }
    time_consistency?: { origins: number; zero_time_mse: number; scenarios: { days: number; mse: number }[] } }
}
const fmt = (v?: number) => typeof v === "number" && Number.isFinite(v) ? v.toFixed(6) : "—"
const colors = ["#dc2626", "#2563eb", "#0d9488", "#9333ea", "#d97706"]

export default function AlgorithmLab() {
  const query = useQuery({queryKey: ["dynamics-experiments"], queryFn: async () => {
    const res = await fetch("/api/v1/training/runs/algorithms/dynamics", {cache: "no-store"})
    if (!res.ok) throw new Error("API " + res.status)
    return (await res.json() as {runs: Run[]}).runs
  }, refetchInterval: 10000})
  const [protocol, setProtocol] = useState("")
  const [algorithm, setAlgorithm] = useState("all")
  const [strict, setStrict] = useState(false)
  const [control, setControl] = useState("")
  const [id, setId] = useState("")
  const all = query.data ?? []
  const groups = [...new Set(all.map(r => r.protocol_id))]
  const active = groups.includes(protocol) ? protocol : groups[0]
  const family = all.filter(r => r.protocol_id === active)
  const controls = [...new Set(family.map(r => r.control_id))]
  const activeControl = controls.includes(control) ? control : controls[0]
  const runs = family.filter(r => (!strict || r.control_id === activeControl) && (algorithm === "all" || r.algorithm.type === algorithm))
  const varying = Object.keys(family[0]?.controls ?? {}).filter(k => new Set(runs.map(r => JSON.stringify(r.controls[k]))).size > 1)
  const selected = runs.find(r => r.id === id) ?? runs[0]
  const horizons = [...new Set(runs.flatMap(r => (r.report.test.rollout ?? []).map(m => m.horizon)))].sort((a,b)=>a-b)
  const data = horizons.map(h => Object.assign({horizon: h}, ...runs.map(r => ({[r.id]: r.report.test.rollout?.find(m=>m.horizon===h)?.mse}))))
  return <div className="space-y-5">
    <header><div className="text-xs text-red-500 tracking-widest">MODEL LAB / MWM-D</div><h1 className="text-2xl font-semibold">Algorithm Lab</h1><p className="text-sm muted">Dynamics research · recorded experiment results · research only</p></header>
    <AlgorithmJobs />
    {query.isPending && <p>Loading experiments…</p>}
    {query.error && <p role="alert">{String(query.error)}</p>}
    {!query.isPending && !query.error && !all.length && <section className="panel p-5">No completed dynamics experiments. Run scripts/train_dynamics.py with --dynamics and a new output directory.</section>}
    {family.length > 0 && <>
      <section className="panel p-4 space-y-3">
        <div className="flex flex-wrap items-center gap-3"><h2 className="font-semibold">Experiment protocol</h2><select aria-label="Protocol" className="control" value={active} onChange={e=>setProtocol(e.target.value)}>{groups.map(g=><option key={g} value={g}>{all.find(r=>r.protocol_id===g)?.config.data?.split("/").pop() ?? "Dataset"} · {all.filter(r=>r.protocol_id===g).length} runs · {g.slice(0,8)}</option>)}</select></div>
        <p className="text-xs muted">Research groups share recorded dataset, patient splits and observation model. Training settings may differ. Strict mode matches recorded controls, not verified file contents.</p>
        <div className="flex flex-wrap gap-3 items-center"><select aria-label="Algorithm filter" className="control" value={algorithm} onChange={e=>setAlgorithm(e.target.value)}>{["all","mlp","residual","time_gated_residual","neural_ode"].map(a=><option key={a} value={a}>{a==="all"?"All algorithms":a}</option>)}</select><label className="text-xs"><input type="checkbox" checked={strict} onChange={e=>setStrict(e.target.checked)}/> Strict algorithm comparison</label>{strict&&<select aria-label="Matched training settings" className="control" value={activeControl} onChange={e=>setControl(e.target.value)}>{controls.map(k=>{const r=family.find(x=>x.control_id===k);return <option key={k} value={k}>{r?.config.epochs??"—"} epochs · LR {r?.config.lr??"—"} · Time λ {r?.config.time_weight??0} · Clinical λ {r?.config.clinical_weight??0} · {k.slice(0,8)}</option>})}</select>}</div>
        <p className="text-xs muted">{runs.length} runs · {varying.length ? "Different training controls: "+varying.join(", ") : "No recorded control differences"}{!runs.length?" · No matching runs":""}</p>
        <div className="overflow-x-auto"><table className="w-full text-xs text-left"><thead><tr>{["Run","Algorithm","Gate / τ or RK4 step","Parameters","Epochs (actual/max)","LR","Time λ","Clinical λ","Batch","Patience","Rollout","Seed","Device","Best epoch","Latent MSE ↓","Zero-time ↓","TC30 ↓","TC90 ↓","TC180 ↓"].map(v=><th key={v} className="p-3 whitespace-nowrap">{v}</th>)}</tr></thead><tbody>{runs.map(r=><tr key={r.id} className="border-t border-border"><td className="p-3"><button className="underline" onClick={()=>setId(r.id)}>{r.id}</button></td><td>{r.algorithm.type}</td><td>{r.algorithm.type==="neural_ode"?`RK4 / ${r.algorithm.step_days??30}d`:`${r.algorithm.gate??"—"} / ${r.algorithm.tau_days??"—"}`}</td><td>{r.config.parameters??"—"}</td><td>{r.history[r.history.length-1]?.epoch??"—"} / {r.config.epochs??"—"}</td><td>{r.config.lr??"—"}</td><td>{r.config.time_weight??0}</td><td>{r.config.clinical_weight??0}</td><td>{r.config.batch_size??"—"}</td><td>{r.config.patience??"—"}</td><td>{r.config.rollout_steps??"—"}</td><td>{r.config.seed??"—"}</td><td>{r.config.device??"—"}</td><td>{r.report.best_epoch??"—"}</td><td>{fmt(r.report.test.mse)}</td><td>{fmt(r.report.time_consistency?.zero_time_mse)}</td>{[30,90,180].map(d=><td key={d}>{fmt(r.report.time_consistency?.scenarios.find(s=>s.days===d)?.mse)}</td>)}</tr>)}</tbody></table></div>
      </section>
      {selected && <><section className="panel p-4 space-y-3"><h2 className="font-semibold">Multi-step latent MSE</h2><p className="text-xs muted">Visit-step horizons, not elapsed days.</p><ResponsiveContainer width="100%" height={280}><LineChart data={data}><CartesianGrid vertical={false} stroke="var(--border)"/><XAxis dataKey="horizon"/><YAxis/><Tooltip/><Legend/>{runs.map((r,i)=><Line key={r.id} dataKey={r.id} stroke={colors[i%colors.length]} dot={false}/>)}</LineChart></ResponsiveContainer></section>
      <section className="panel p-4 space-y-3"><div className="flex flex-wrap gap-3 items-center"><h2 className="font-semibold">Run detail</h2><select aria-label="Run" className="control" value={selected.id} onChange={e=>setId(e.target.value)}>{runs.map(r=><option key={r.id}>{r.id}</option>)}</select></div>
      <p className="text-xs muted">Time consistency origins: {selected.report.time_consistency?.origins??"—"} · fixed action, no new observations</p>
      <ResponsiveContainer width="100%" height={250}><LineChart data={selected.history}><XAxis dataKey="epoch"/><YAxis/><Tooltip/><Legend/><Line dataKey="train_loss" stroke="#64748b" dot={false}/><Line dataKey="val_loss" stroke="#dc2626" dot={false}/></LineChart></ResponsiveContainer>
      {selected.history.some(h=>h.train_clinical_loss!==undefined) && <><h3 className="text-sm font-semibold">Clinical prediction loss · λ {selected.config.clinical_weight??0}</h3><p className="text-xs muted">Unweighted normalized observed-entry MSE; zero when disabled.</p><ResponsiveContainer width="100%" height={220}><LineChart data={selected.history}><XAxis dataKey="epoch"/><YAxis/><Tooltip/><Legend/><Line dataKey="train_clinical_loss" stroke="#2563eb" dot={false}/></LineChart></ResponsiveContainer></>}
      {selected.history.some(h=>h.train_time_loss!==undefined) && <><h3 className="text-sm font-semibold">Time consistency loss · λ {selected.config.time_weight??0}</h3><p className="text-xs muted">Unweighted temporal loss; zero when disabled. Validation loss excludes regularization.</p><ResponsiveContainer width="100%" height={220}><LineChart data={selected.history}><XAxis dataKey="epoch"/><YAxis/><Tooltip/><Legend/><Line dataKey="train_time_loss" stroke="#0d9488" dot={false}/></LineChart></ResponsiveContainer></>}
      <div className="overflow-x-auto"><table className="w-full text-xs text-left"><thead><tr><th className="p-2">Clinical feature</th><th>Normalized RMSE</th><th>Raw MAE</th><th>Raw RMSE</th><th>Baseline MAE</th><th>Improvement</th><th>R²</th><th>Bias</th><th>Count</th></tr></thead><tbody>{Object.entries(selected.report.test.per_feature??{}).map(([k,v])=><tr key={k} className="border-t border-border"><td className="p-2">{k}</td><td>{fmt(v.normalized_rmse)}</td><td>{fmt(v.mae)}</td><td>{fmt(v.rmse)}</td><td>{fmt(v.baseline_mae)}</td><td>{typeof v.mae_improvement === 'number' && Number.isFinite(v.mae_improvement) ? `${(100*v.mae_improvement).toFixed(2)}%` : '—'}</td><td>{fmt(v.r2)}</td><td>{fmt(v.bias)}</td><td>{v.count??'—'}</td></tr>)}</tbody></table></div>
      <details><summary className="text-sm cursor-pointer">Recorded configuration</summary><pre className="overflow-auto text-xs p-3">{JSON.stringify({protocol_id:selected.protocol_id,control_id:selected.control_id,config_id:selected.config_id,config:selected.config},null,2)}</pre></details></section>
      <StateEvolution key={selected.id} runId={selected.id} runIds={all.map(r=>r.id)}/>
    </>}
    </>}
  </div>
}
