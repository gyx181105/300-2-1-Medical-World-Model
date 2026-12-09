import type { RolloutMetric } from "./dynamics"

export interface TrainingRun {
  id: string
  model: string
  version: string | null
  status: "completed" | "incomplete"
  research_only: boolean
  epoch: number
  max_epochs: number | null
  train_loss: number | null
  val_loss: number | null
  best_epoch: number | null
  test_mse: number | null
  test_nll?: number | null
  patient_picp90?: number | null
  improvement?: number | null
  rollout?: RolloutMetric[]
}

export interface HistoryPoint {
  epoch: number
  train_nll?: number
  val_nll?: number
  train_loss: number
  val_loss: number
  val_baseline_mse: number
  best: boolean
  train_supervised_loss?: number
  train_clinical_loss?: number
  train_weighted_clinical_loss?: number
  train_time_loss?: number
  val_latent_loss?: number
  val_clinical_loss?: number
  val_composite_loss?: number
  train_clinical_loss_h1?: number | null
  train_clinical_loss_h2?: number | null
  train_clinical_loss_h3?: number | null
  train_clinical_loss_h4?: number | null
  train_clinical_loss_h5?: number | null
  val_clinical_loss_h1?: number | null
  val_clinical_loss_h2?: number | null
  val_clinical_loss_h3?: number | null
  val_clinical_loss_h4?: number | null
  val_clinical_loss_h5?: number | null
  val_clinical_count_h1?: number
  val_clinical_count_h2?: number
  val_clinical_count_h3?: number
  val_clinical_count_h4?: number
  val_clinical_count_h5?: number
}

export interface FeatureMetrics {
  count: number
  normalized_rmse: number | null
  baseline_rmse: number | null
  mae: number | null
  rmse: number | null
}

export interface Evaluation {
  model: string
  research_only: boolean
  best_epoch: number
  best_val_loss: number

  test: {
    overall?: { mse: number; nll: number; crps: number; intervals: Record<string, {picp: number; mpiw: number}> }
    mse: number
    rmse: number
    baseline_mse: number
    baseline_rmse: number
    improvement: number | null
    rollout?: RolloutMetric[]
    cosine_similarity?: number
    count?: number
    masked_count?: number
    observed_count?: number
    actual_mask_ratio?: number
    baseline_type?: string
    metric_space?: string
    per_feature?: Record<string, FeatureMetrics>
  }
}

export interface TrainingDetail extends TrainingRun {
  config: Record<string, unknown>
  evaluation: Evaluation | null
  files: {
    name: string
    size_bytes: number
  }[]
}
