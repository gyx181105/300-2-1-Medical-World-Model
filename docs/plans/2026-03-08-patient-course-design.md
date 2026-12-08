# Patient Course (msp-v02) — Design

## Goal
Studio 独立入口浏览 `artifacts/msp-v02` 合成患者全病程，服务研究对照（真实轨迹 vs Simulation Lab）。

## Decisions
- Purpose: 研究对照（趋势图 + 治疗标注）
- Data: Vite 静态中间件挂载 `/msp-v02` → `artifacts/msp-v02`（不经后端 API）
- UX: 左列表 + 右详情（header / summary / trends / visit table / outcomes）

## Surface
- Route: `/patients`
- Nav: WORKSPACE → Patient Course
- Query: `?id=SYN00007`

## Out of scope
- 模型预测、与 Simulation 自动联动、队列散点、后端 API
