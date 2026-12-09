import { useState } from "react"
import { Button } from "../components/ui/button"

export type ReportItem = {
  id: string; group: string; architecture: string; dataset: string;
  split: string; modified_at?: number; mse?: number | null
  variant?: string
  artifactPath?: string
}

function variantTone(variant?: string) {
  const v = (variant ?? "").toLowerCase()
  if (v === "baseline") return "border-slate-400/40 bg-slate-500/10 text-slate-700 dark:text-slate-300"
  if (v === "partial") return "border-teal-500/30 bg-teal-500/10 text-teal-700 dark:text-teal-300"
  if (v === "full") return "border-violet-500/30 bg-violet-500/10 text-violet-700 dark:text-violet-300"
  return "border-border bg-muted text-muted-foreground"
}

export default function BenchmarkReportPicker({items, active, selected, onGroup, onSelection, onRefresh, refreshing, crossGroup=false, onDelete, deleting=false, deleteHint, offerObservationDelete=false}: {
  items: ReportItem[]; active: string | undefined; selected: string[];
  onGroup: (group: string) => void; onSelection: (ids: string[]) => void;
  onRefresh: () => void; refreshing: boolean; crossGroup?: boolean;
  onDelete?: (ids: string[], opts?: { includeObservation?: boolean }) => void | Promise<void>; deleting?: boolean; deleteHint?: string
  offerObservationDelete?: boolean
}) {
  const [search, setSearch] = useState("")
  const [architecture, setArchitecture] = useState("")
  const [split, setSplit] = useState("")
  const [onlyGroup, setOnlyGroup] = useState(false)
  const [expanded, setExpanded] = useState(true)
  const visible = items.filter(r => (!onlyGroup || r.group === active)
    && (!architecture || r.architecture === architecture)
    && (!split || r.split === split)
    && [r.id,r.architecture,r.dataset,r.group,r.variant,r.artifactPath].join(" ").toLowerCase().includes(search.trim().toLowerCase()))
  const architectures = [...new Set(items.map(r => r.architecture))].sort()
  const splits = [...new Set(items.map(r => r.split))]
  const selectedItems = items.filter(r => selected.includes(r.id))
  const protocolCount = new Set(selectedItems.map(r => r.group)).size

  const toggle = (r: ReportItem) => {
    if (r.group !== active && !crossGroup) {
      onGroup(r.group)
      onSelection([r.id])
      return
    }
    if (r.group !== active && crossGroup) onGroup(r.group)
    if (selected.includes(r.id)) onSelection(selected.filter(id => id !== r.id))
    else onSelection([...selected, r.id])
  }

  const selectVisible = () => {
    const pool = crossGroup
      ? visible
      : visible.filter(r => r.group === active)
    onSelection(pool.map(r => r.id))
  }

  const selectTemporalTrio = () => {
    const rank = (id: string) => {
      const lower = id.toLowerCase()
      if (lower.includes("baseline")) return 0
      if (lower.includes("partial")) return 1
      if (lower.includes("full")) return 2
      return 9
    }
    const trio = [...visible]
      .filter(r => rank(r.id) < 9)
      .sort((a, b) => rank(a.id) - rank(b.id) || b.modified_at! - a.modified_at!)
    const picked: ReportItem[] = []
    for (const variant of [0, 1, 2]) {
      const hit = trio.find(r => rank(r.id) === variant && !picked.some(p => p.id === r.id))
      if (hit) picked.push(hit)
    }
    if (picked.length) {
      onGroup(picked[0].group)
      onSelection(picked.map(r => r.id))
    }
  }

  const canTemporal = visible.some(r => /baseline|partial|full/i.test(r.id))

  function confirmDelete(targets: ReportItem[]) {
    if (!onDelete || !targets.length) return
    const paths = targets.map((r) => r.artifactPath || `artifacts/${r.id}`).join("\n• ")
    const labels = targets.map((r) => `${r.variant ? r.variant + " · " : ""}${r.id}`).join("\n• ")
    const ok = window.confirm(
      `Delete ${targets.length} report${targets.length > 1 ? "s" : ""}?\n\n• ${labels}\n\nPaths:\n• ${paths}\n\n${deleteHint ?? "This permanently removes local artifacts."}`,
    )
    if (!ok) return
    let alsoObs = false
    if (offerObservationDelete) {
      alsoObs = window.confirm(
        "Also delete paired observation checkpoints (mwm-o-*)?\n\nOK = delete mwm-d-* and matching mwm-o-*\nCancel = delete dynamics folders only (mwm-d-*)",
      )
    }
    void onDelete(targets.map((r) => r.id), { includeObservation: alsoObs })
  }

  return <div className="flex flex-col gap-3">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <div>
        <h3 className="font-semibold">Report library</h3>
        <p className="text-xs muted">{items.length} reports · {selected.length} selected · latest first</p>
      </div>
      <div className="flex flex-wrap gap-2">
        <button className="control" onClick={onRefresh} disabled={refreshing}>{refreshing?"Refreshing…":"Refresh"}</button>
        <button className="control" onClick={()=>setExpanded(!expanded)}>{expanded?"Collapse library":"Show library"}</button>
      </div>
    </div>
    {expanded&&<>
      <div className="flex flex-wrap gap-2">
        <input className="control flex-1 min-w-[180px]" aria-label="Search reports" placeholder="Search Baseline / Partial / Full, dataset or run id…" value={search} onChange={e=>setSearch(e.target.value)}/>
        <select className="control" aria-label="Architecture" value={architecture} onChange={e=>setArchitecture(e.target.value)}><option value="">All architectures</option>{architectures.map(a=><option key={a}>{a}</option>)}</select>
        <select className="control" aria-label="Split" value={split} onChange={e=>setSplit(e.target.value)}><option value="">All splits</option>{splits.map(s=><option key={s}>{s}</option>)}</select>
        <label className="flex items-center gap-2 text-xs"><input type="checkbox" checked={onlyGroup} onChange={e=>setOnlyGroup(e.target.checked)}/>Current protocol only</label>
      </div>
      <div className="flex flex-wrap items-center gap-2 text-xs">
        {canTemporal && crossGroup && (
          <button className="control" type="button" onClick={selectTemporalTrio}>
            Select temporal trio
          </button>
        )}
        <button className="control" type="button" onClick={selectVisible}>
          {crossGroup ? "Select visible" : "Select visible in protocol"}
        </button>
        <button className="control" type="button" onClick={()=>onSelection([])}>Clear selection</button>
        {onDelete && (
          <Button
            type="button"
            variant="destructive"
            size="xs"
            disabled={!selected.length || deleting}
            title={deleteHint}
            onClick={() => confirmDelete(selectedItems)}
          >
            {deleting ? "Deleting…" : `Delete selected (${selected.length})`}
          </Button>
        )}
        <span className="muted">
          {visible.length} matches ·{" "}
          {crossGroup
            ? "cross-protocol compare enabled for temporal variants"
            : "selecting another protocol replaces selection"}
        </span>
      </div>
      {crossGroup && protocolCount > 1 && (
        <div className="rounded-md border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-[11px] text-amber-800 dark:text-amber-200">
          Selected runs span {protocolCount} protocols (different observation checkpoints). Expected for Baseline / Partial / Full ablation — compare clinical metrics, not latent loss alone.
        </div>
      )}
      <div className="max-h-[360px] overflow-auto rounded-lg border border-border">
        <table className="w-full text-xs text-left">
          <thead className="sticky top-0 bg-background">
            <tr>
              {["", "Variant", "Model", "Artifact", "Dataset", "Split", "Modified", "MSE", ...(onDelete ? ["Actions"] : [])].map((v, i) => (
                <th key={i} className="p-2 whitespace-nowrap">{v}</th>
              ))}
            </tr>
          </thead>
          <tbody>{visible.map(r=>{
            const locked = !crossGroup && r.group !== active
            const variant = r.variant || "run"
            return <tr key={r.id} className={"border-t border-border "+(selected.includes(r.id)?"bg-muted":"")+(locked?" opacity-80":"")}>
            <td className="p-2"><input type="checkbox" aria-label={"Select "+r.id} checked={selected.includes(r.id)} onChange={()=>toggle(r)} title={locked && !crossGroup ? "Different protocol — will replace current selection" : undefined}/></td>
            <td className="p-2">
              <span className={`inline-flex rounded-full border px-2 py-0.5 text-[10px] font-medium capitalize ${variantTone(variant)}`}>
                {variant}
              </span>
            </td>
            <td className="p-2">
              <button className="text-left font-medium" onClick={()=>toggle(r)}>{r.architecture}</button>
            </td>
            <td className="p-2">
              <div className="font-mono text-[11px] muted max-w-[220px] truncate" title={r.artifactPath || r.id}>
                {r.artifactPath || r.id}
              </div>
              <div className="muted text-[10px] max-w-[220px] truncate" title={r.group}>protocol {r.group.slice(0, 12)}</div>
            </td>
            <td className="p-2">{r.dataset}</td>
            <td className="p-2 whitespace-nowrap">{r.split}</td>
            <td className="p-2 whitespace-nowrap">{r.modified_at?new Date(r.modified_at*1000).toLocaleString():"—"}</td>
            <td className="p-2 tabular-nums">{typeof r.mse==="number"?r.mse.toPrecision(5):"—"}</td>
            {onDelete && (
              <td className="p-2">
                <Button
                  type="button"
                  variant="ghost"
                  size="xs"
                  className="text-destructive hover:text-destructive"
                  disabled={deleting}
                  onClick={() => confirmDelete([r])}
                >
                  Delete
                </Button>
              </td>
            )}
          </tr>})}
          </tbody>
        </table>
        {!visible.length&&<p className="p-4 text-sm muted">No matching reports. Clear filters or refresh.</p>}
      </div>
    </>}
    <div className="flex flex-wrap gap-2">{selectedItems.map(r=><button key={r.id} className="control text-xs" title={r.artifactPath || r.id} onClick={()=>onSelection(selected.filter(id=>id!==r.id))}>{(r.variant ? r.variant + " · " : "") + r.architecture} · {r.id.replace(/^mwm-[od]-/, "").slice(-12)} ×</button>)}</div>
  </div>
}
