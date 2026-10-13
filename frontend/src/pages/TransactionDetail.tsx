import { useEffect, useState } from "react";
import { useNavigate, useParams } from "react-router-dom";
import AppShell from "../components/layout/AppShell";
import RiskBadge from "../components/RiskBadge";
import FactorList from "../components/FactorList";
import { LoadingState, ErrorState } from "../components/AsyncStates";
import { api, ApiError } from "../api/client";
import type { TransactionDetailOut } from "../api/types";
import { formatCurrency, formatDateTime, formatPercent, titleCase } from "../lib/format";

export default function TransactionDetail() {
  const { transactionId } = useParams<{ transactionId: string }>();
  const navigate = useNavigate();
  const [record, setRecord] = useState<TransactionDetailOut | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!transactionId) return;
    setLoading(true);
    setError(null);
    api
      .getTransaction(transactionId)
      .then(setRecord)
      .catch((err) => setError(err instanceof ApiError ? err.message : "Failed to load transaction."))
      .finally(() => setLoading(false));
  }, [transactionId]);

  return (
    <AppShell
      title={transactionId ?? "Transaction"}
      description="Full detail for a single scored transaction."
      actions={
        <button onClick={() => navigate("/transactions")} className="border border-line px-3 py-1.5 text-xs font-medium text-ink-700 hover:bg-panel">
          Back to history
        </button>
      }
    >
      {loading && <LoadingState label="Loading transaction\u2026" />}
      {error && <ErrorState message={error} />}

      {!loading && !error && record && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <div className="space-y-4">
            <div className="border border-line bg-panel p-5">
              <div className="flex items-start justify-between gap-3">
                <div>
                  <p className="text-xs uppercase tracking-wide text-ink-400">Prediction</p>
                  <p className="mt-1 text-2xl font-semibold text-ink-900">{titleCase(record.prediction)}</p>
                </div>
                <RiskBadge level={record.risk_level} />
              </div>
              <div className="mt-4 grid grid-cols-2 gap-4 border-t border-line pt-4 text-sm">
                <div>
                  <p className="text-ink-600">Fraud probability</p>
                  <p className="font-mono text-lg text-ink-900">{formatPercent(record.fraud_probability)}</p>
                </div>
                <div>
                  <p className="text-ink-600">Scored at</p>
                  <p className="font-mono text-sm text-ink-900">{formatDateTime(record.created_at)}</p>
                </div>
              </div>
            </div>

            {record.top_factors && record.top_factors.length > 0 && (
              <div>
                <h3 className="mb-2 text-sm font-medium text-ink-900">Contributing factors</h3>
                <FactorList factors={record.top_factors} />
              </div>
            )}
          </div>

          <div className="border border-line bg-panel p-5">
            <h3 className="mb-3 text-sm font-medium text-ink-900">Transaction details</h3>
            <dl className="divide-y divide-line text-sm">
              <Row label="Amount" value={formatCurrency(record.amount)} mono />
              <Row label="Type" value={titleCase(record.transaction_type)} />
              <Row label="Location" value={record.location} />
              <Row label="Merchant category" value={record.merchant_category ? titleCase(record.merchant_category) : "\u2014"} />
              <Row label="Foreign transaction" value={record.is_foreign_transaction ? "Yes" : "No"} />
              <Row label="Account age" value={record.account_age_days != null ? `${record.account_age_days} days` : "\u2014"} mono />
              <Row
                label="Customer's typical amount (30d)"
                value={record.customer_avg_amount_30d != null ? formatCurrency(record.customer_avg_amount_30d) : "\u2014"}
                mono
              />
              <Row
                label="Transactions, last 24h"
                value={record.num_transactions_last_24h != null ? String(record.num_transactions_last_24h) : "\u2014"}
                mono
              />
              <Row label="Model version" value={record.model_version ?? "\u2014"} mono />
            </dl>
          </div>
        </div>
      )}
    </AppShell>
  );
}

function Row({ label, value, mono }: { label: string; value: string; mono?: boolean }) {
  return (
    <div className="flex items-center justify-between py-2">
      <dt className="text-ink-600">{label}</dt>
      <dd className={mono ? "font-mono text-ink-900" : "text-ink-900"}>{value}</dd>
    </div>
  );
}
