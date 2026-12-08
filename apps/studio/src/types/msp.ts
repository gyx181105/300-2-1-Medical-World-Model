export type MspManifest = {
  n: number
  seed: number
  max_visits: number
  data_source: string
  research_only: boolean
  patient_ids: string[]
}

export type MspPatientMeta = {
  patient_id: string
  sex: string
  age_at_index: number
  diagnosis_date: string
  bclc_stage: string
  child_pugh: string
  etiology: string
  data_source: string
  research_only: boolean
}

export type MspFeatures = {
  afp: number
  alt: number
  ast: number
  tbil: number
  albumin: number
  inr: number
  platelet: number
  creatinine: number
  tumor_size_cm: number
  tumor_number: number
}

export type MspTreatment = {
  days_from_index: number
  modality: string
  dose_intensity: number
  notes: string | null
  available_day: number
}

export type MspVisit = {
  observation: {
    visit_index: number
    days_from_index: number
    delta_t_days: number
    features: MspFeatures
    missing_mask: Record<keyof MspFeatures, boolean>
    available_day: number
  }
  treatments: MspTreatment[]
  delta_t_days: number
}

export type MspOutcome = {
  days_from_index: number
  event: string
  occurred: boolean
  notes: string | null
}

export type MspTrajectory = {
  patient: MspPatientMeta
  visits: MspVisit[]
  outcomes: MspOutcome[]
}

export type MspPatientSummary = {
  patient_id: string
  sex: string
  age_at_index: number
  bclc_stage: string
  child_pugh: string
  etiology: string
  visits: number
  treatments: number
  span_days: number
  progression: boolean
}

export const MSP_FEATURE_KEYS = [
  "afp",
  "alt",
  "ast",
  "tbil",
  "albumin",
  "inr",
  "platelet",
  "creatinine",
  "tumor_size_cm",
  "tumor_number",
] as const satisfies ReadonlyArray<keyof MspFeatures>

export const MSP_FEATURE_UNITS: Record<keyof MspFeatures, string> = {
  afp: "ng/mL",
  alt: "U/L",
  ast: "U/L",
  tbil: "μmol/L",
  albumin: "g/L",
  inr: "",
  platelet: "×10⁹/L",
  creatinine: "mg/dL",
  tumor_size_cm: "cm",
  tumor_number: "count",
}

export const MSP_FEATURE_LABELS: Record<keyof MspFeatures, string> = {
  afp: "AFP",
  alt: "ALT",
  ast: "AST",
  tbil: "TBIL",
  albumin: "Albumin",
  inr: "INR",
  platelet: "Platelet",
  creatinine: "Creatinine",
  tumor_size_cm: "Tumor size",
  tumor_number: "Tumor number",
}
