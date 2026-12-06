
import type {
      TrainingRun,
      TrainingDetail,
      HistoryPoint,
    } from "../types/training"
    
    const BASE = "/api/v1/training/runs"
    
    async function getJson<T>(
      path: string
    ): Promise<T> {
    
      const response = await fetch(path, {
        cache: "no-store",
      })
    
      if (!response.ok) {
        throw new Error(
          `API Error: ${response.status}`
        )
      }
    
      return response.json() as Promise<T>
    }
    
    export async function fetchRuns() {
    
      const result = await getJson<{
        runs: TrainingRun[]
      }>(BASE)
    
      return result.runs
    }
    
    export function fetchRun(id: string) {
    
      return getJson<TrainingDetail>(
        `${BASE}/${encodeURIComponent(id)}`
      )
    }
    
    export async function fetchHistory(
      id: string
    ) {
    
      const result = await getJson<{
        history: HistoryPoint[]
      }>(
        `${BASE}/${encodeURIComponent(id)}/history`
      )
    
      return result.history
    }
    