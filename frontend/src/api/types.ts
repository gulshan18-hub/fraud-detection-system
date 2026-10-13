// Mirrors backend/app/schemas/transaction.py. Keep these two in sync by
// hand -- there's no shared codegen step in this scaffold (see README
// future improvements for turning this into an OpenAPI-generated client).

export type Prediction = "legitimate" | "suspicious" | "fraudulent";
export type RiskLevel = "LOW" | "MEDIUM" | "HIGH";

export interface TransactionInput {
  amount: number;
  transaction_type: string;
  location: string;
  merchant_category?: string | null;
  is_foreign_transaction?: boolean | null;
  account_age_days?: number | null;
  customer_avg_amount_30d?: number | null;
  num_transactions_last_24h?: number | null;
  hour_of_day?: number | null;
}

export interface ContributingFactor {
  feature: string;
  contribution: "High" | "Medium" | "Low";
  direction: "increases_risk" | "decreases_risk";
  detail?: string | null;
  source?: string | null;
}

export interface PredictionResponse {
  transaction_id: string;
  prediction: Prediction;
  fraud_probability: number;
  risk_level: RiskLevel;
  important_factors: ContributingFactor[];
  transaction_details: TransactionInput;
  prediction_timestamp: string;
  explanation_summary: string;
  model_version: string;
}

export interface BatchPredictionSummary {
  total_transactions: number;
  fraudulent_count: number;
  suspicious_count: number;
  legitimate_count: number;
  results: PredictionResponse[];
}

export interface TransactionRecordOut {
  id: number;
  transaction_id: string;
  amount: number;
  transaction_type: string;
  location: string;
  merchant_category?: string | null;
  prediction: Prediction;
  fraud_probability: number;
  risk_level: RiskLevel;
  model_version?: string | null;
  created_at: string;
}

export interface TransactionDetailOut extends TransactionRecordOut {
  is_foreign_transaction?: number | null;
  account_age_days?: number | null;
  customer_avg_amount_30d?: number | null;
  num_transactions_last_24h?: number | null;
  hour_of_day?: number | null;
  top_factors?: ContributingFactor[] | null;
}

export interface PaginatedTransactions {
  total: number;
  page: number;
  page_size: number;
  items: TransactionRecordOut[];
}

export interface TransactionFilters {
  page?: number;
  page_size?: number;
  risk_level?: RiskLevel | "";
  prediction?: Prediction | "";
  transaction_type?: string;
  search?: string;
  date_from?: string;
  date_to?: string;
}

export interface FeatureImportance {
  feature: string;
  importance: number;
  source: string;
}

export interface ModelInfoResponse {
  model_name: string;
  model_version: string;
  trained_at: string;
  features: string[];
  test_metrics: Record<string, number | number[][]>;
  risk_thresholds: Record<string, number>;
  global_feature_importance: FeatureImportance[];
}

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
}

export interface AnalyticsSummary {
  total_transactions: number;
  fraudulent_count: number;
  suspicious_count: number;
  legitimate_count: number;
  fraud_percentage: number;
}

export interface TrendPoint {
  date: string;
  total: number;
  fraudulent: number;
  suspicious: number;
  legitimate: number;
}

export interface TypeBreakdown {
  transaction_type: string;
  total: number;
  fraudulent: number;
  fraud_rate: number;
}

export interface ProbabilityBucket {
  bucket: string;
  count: number;
}

export interface AnalyticsResponse {
  summary: AnalyticsSummary;
  risk_distribution: Record<RiskLevel, number>;
  trend: TrendPoint[];
  by_transaction_type: TypeBreakdown[];
  probability_distribution: ProbabilityBucket[];
}
