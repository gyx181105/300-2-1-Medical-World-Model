import { useState } from "react"

export type ReportItem = {
  id: string; group: string; architecture: string; dataset: string;
  split: string; modified_at?: number; mse?: number | null
}

export default function BenchmarkReportPicker({items, active, selected, onGroup, onSelection, onRefresh, refreshing}: {
  items: ReportItem[]; active: string | undefined; selected: string[];
  onGroup: (group: string) => void; onSelection: (ids: string[]) => void;
  onRefresh: () => void; refreshing: boolean
}) {
  const [search, setSearch] = useState("")
  const [architecture, setArchitecture] = useState("")
  const [split, setSplit] = useState("")
  const [onlyGroup, setOnlyGroup] = useState(false)
  const [expanded, setExpanded] = useState(true)
  const visible = items.filter(r => (!onlyGroup || r.group === active)
    && (!architecture || r.architecture === architecture)
    && (!split || r.split === split)
    && [r.id,r.architecture,r.dataset,r.group].join(" ").toLowerCase().includes(search.trim().toLowerCase()))
  const architectures = [...new Set(items.map(r => r.architecture))].sort()
  const splits = [...new Set(items.map(r => r.split))]
  const toggle = (r: ReportItem) => {
    if (r.group !== active) { onGroup(r.group); onSelection([r.id]); return }
    if (selected.includes(r.id)) onSelection(selected.filter(id => id !== r.id))
    else if (selected.length < 6) onSelection([...selected,r.id])
  }
  return <div className="space-y-3">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <div><h3 className="font-semibold">Report library</h3><p className="text-xs muted">{items.length} reports · {selected.length}/6 selected · latest first</p></div>
      <div className="flex flex-wrap gap-2">
        <button className="control" onClick={onRefresh} disabled={refreshing}>{refreshing?"Refreshing…":"Refresh"}</button>
        <button className="control" onClick={()=>setExpanded(!expanded)}>{expanded?"Collapse library":"Show library"}</button>
      </div>
    </div>
    {expanded&&<>
      <div className="flex flex-wrap gap-2">
        <input className="control flex-1 min-w-[180px]" aria-label="Search reports" placeholder="Search algorithm, dataset or report ID…" value={search} onChange={e=>setSearch(e.target.value)}/>
        <select className="control" aria-label="Architecture" value={architecture} onChange={e=>setArchitecture(e.target.value)}><option value="">All architectures</option>{architectures.map(a=><option key={a}>{a}</option>)}</select>
        <select className="control" aria-label="Split" value={split} onChange={e=>setSplit(e.target.value)}><option value="">All splits</option>{splits.map(s=><option key={s}>{s}</option>)}</select>
        <label className="flex items-center gap-2 text-xs"><input type="checkbox" checked={onlyGroup} onChange={e=>setOnlyGroup(e.target.checked)}/>Current protocol only</label>
      </div>
      <div className="flex flex-wrap items-center gap-2 text-xs">
        <button className="control" onClick={()=>onSelection(visible.filter(r=>r.group===active).slice(0,6).map(r=>r.id))}>Select visible in protocol (max 6)</button>
        <button className="control" onClick={()=>onSelection([])}>Clear selection</button>
        <span className="muted">{visible.length} matches · selecting another protocol replaces selection</span>
      </div>
      <div className="max-h-[320px] overflow-auto rounded-lg border border-border">
        <table className="w-full text-xs text-left">
          <thead className="sticky top-0 bg-background"><tr>{["","Architecture / Report","Dataset","Split / Protocol","Modified","MSE"].map((v,i)=><th key={i} className="p-2 whitespace-nowrap">{v}</th>)}</tr></thead>
          <tbody>{visible.map(r=><tr key={r.id} className={"border-t border-border "+(selected.includes(r.id)?"bg-muted":"")}>
            <td className="p-2"><input type="checkbox" aria-label={"Select "+r.id} checked={selected.includes(r.id)} disabled={r.group===active&&!selected.includes(r.id)&&selected.length>=6} onChange={()=>toggle(r)}/></td>
            <td className="p-2"><button className="text-left font-medium" onClick={()=>{onGroup(r.group);onSelection([r.id])}}>{r.architecture}</button><div className="muted max-w-[260px] truncate" title={r.id}>{r.id}</div></td>
            <td className="p-2">{r.dataset}</td><td className="p-2 whitespace-nowrap">{r.split}<div className="muted" title={r.group}>{r.group.slice(0,16)}</div></td>
            <td className="p-2 whitespace-nowrap">{r.modified_at?new Date(r.modified_at*1000).toLocaleString():"—"}</td>
            <td className="p-2 tabular-nums">{typeof r.mse==="number"?r.mse.toPrecision(5):"—"}</td>
          </tr>)}</tbody>
        </table>
        {!visible.length&&<p className="p-4 text-sm muted">No matching reports. Clear filters or refresh.</p>}
      </div>
    </>}
    <div className="flex flex-wrap gap-2">{items.filter(r=>selected.includes(r.id)).map(r=><button key={r.id} className="control text-xs" title={r.id} onClick={()=>onSelection(selected.filter(id=>id!==r.id))}>{r.architecture} · {r.id.slice(-8)} ×</button>)}</div>
  </div>
}
