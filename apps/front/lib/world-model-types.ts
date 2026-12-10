export type SemanticPatient = {
  id: string;
  patient_no: string;
  name: string;
  gender: string;
  birth_date: string;
  department: string;
  primary_diagnosis: string;
  risk_level: "high" | "medium" | "low";
  status: string;
  completeness: number;
  last_visit_at: string;
  fact_count: number;
  abnormal_fact_count: number;
};

export type SemanticEvidence = {
  id: string;
  source_type: string;
  source_system: string;
  document_name: string;
  excerpt: string;
  locator: string;
  recorded_at: string;
};

export type SemanticFact = {
  id: string;
  event_id: string | null;
  concept_code: string;
  concept_name: string;
  category: string;
  value: string;
  unit: string;
  status: string;
  observed_at: string;
  confidence: number;
  attributes: Record<string, unknown> | null;
  evidences: SemanticEvidence[];
};

export type SemanticEvent = {
  id: string;
  event_type: string;
  title: string;
  summary: string;
  occurred_at: string;
  source_system: string;
  source_record_id: string;
  raw_text: string;
  fact_ids: string[];
};

export type SemanticPatientProfile = {
  patient: SemanticPatient;
  summary: {
    fact_count: number;
    abnormal_count: number;
    active_medication_count: number;
    evidence_count: number;
    category_counts: Record<string, number>;
  };
  events: SemanticEvent[];
  facts: SemanticFact[];
};
