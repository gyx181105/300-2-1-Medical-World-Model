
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
      improvement: number | null
    }
    
    export interface HistoryPoint {
      epoch: number
      train_loss: number
      val_loss: number
      val_baseline_mse: number
      best: boolean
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
        mse: number
        rmse: number
        baseline_mse: number
        baseline_rmse: number
        improvement: number | null
        masked_count: number
        observed_count: number
        actual_mask_ratio: number
    
        per_feature: Record<
          string,
          FeatureMetrics
        >
      }
    }
    
    export interface TrainingDetail
      extends TrainingRun {
    
      config: Record<string, unknown>
    
      evaluation: Evaluation | null
    
      files: {
        name: string
        size_bytes: number
      }[]
    }
    