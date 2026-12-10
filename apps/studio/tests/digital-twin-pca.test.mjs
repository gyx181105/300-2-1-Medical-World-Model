import assert from "node:assert/strict"
import fs from "node:fs"
import test from "node:test"
import ts from "typescript"

// Exercise the exact PCA implementation used by the Studio page.
const source=fs.readFileSync(new URL("../src/pages/SimulationPage.tsx",import.meta.url),"utf8")
const start=source.indexOf("function projectStates("),end=source.indexOf("function StateSpace(")
assert.ok(start>=0&&end>start)
const js=ts.transpileModule(source.slice(start,end),{compilerOptions:{target:ts.ScriptTarget.ES2022}}).outputText
const project=new Function(js+"\nreturn projectStates")()
const near=(a,b)=>assert.ok(Math.abs(a-b)<1e-8,`${a} != ${b}`)
test("rank one trajectory preserves distances",()=>{
 const r=project([[0,0],[1,2],[2,4]])
 near(r.variance[0],1);near(r.variance[1],0)
 near(Math.hypot(r.points[2].x-r.points[0].x,r.points[2].y-r.points[0].y),Math.sqrt(20))
})
test("orthogonal equal variance",()=>{
 const r=project([[1,0],[-1,0],[0,1],[0,-1]])
 near(r.variance[0],.5);near(r.variance[1],.5)
})
test("degenerate and invalid inputs",()=>{
 for(const rows of [[],[[1]],[[1,2],[1,2]],[[1],[2,3]],[[NaN],[2]]])assert.equal(project(rows),null)
})
test("shared origin and translation invariance",()=>{
 const a=[[0,0,0],[1,2,3],[0,0,0],[3,2,1]]
 const r=project(a),q=project(a.map(v=>v.map(x=>x+10)))
 near(r.points[0].x,r.points[2].x);near(r.points[0].y,r.points[2].y)
 near(r.variance[0],q.variance[0])
 for(let i=0;i<a.length;i++)for(let j=0;j<a.length;j++)near(Math.hypot(r.points[i].x-r.points[j].x,r.points[i].y-r.points[j].y),Math.hypot(q.points[i].x-q.points[j].x,q.points[i].y-q.points[j].y))
})
