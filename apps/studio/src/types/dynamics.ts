export interface RolloutMetric {
      horizon: number
      mse: number
      rmse: number
      baseline_mse: number
      baseline_rmse: number
      cosine_similarity?: number
      improvement: number | null
      count: number
    }