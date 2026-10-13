import { useState } from "react";
import type { FormEvent, ReactNode } from "react";
import AppShell from "../components/layout/AppShell";
import RiskBadge from "../components/RiskBadge";
import FactorList from "../components/FactorList";
import { ErrorState } from "../components/AsyncStates";
import { api, ApiError } from "../api/client";
import type { PredictionResponse, TransactionInput } from "../api/types";
import { formatDateTime, formatPercent, titleCase } from "../lib/format";

const TRANSACTION_TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"];

const EMPTY_FORM = {
  amount: "",
  transaction_type: "PAYMENT",
  location: "",
  merchant_category: "",
  is_foreign_transaction: false,
  account_age_days: "",
  customer_avg_amount_30d: "",
  num_transactions_last_24h: "",
};

export default function SingleTransaction() {
  const [form, setForm] = useState(EMPTY_FORM);
  const [result, setResult] = useState<PredictionResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const update = <K extends keyof typeof EMPTY_FORM>(key: K, value: (typeof EMPTY_FORM)[K]) =>
    setForm((prev) => ({ ...prev, [key]: value }));

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault();
    if (!form.amount || !form.transaction_type || !form.location) {
      setError("Amount, transaction type, and location are required.");
      return;
    }

    const payload: TransactionInput = {
      amount: Number(form.amount),
      transaction_type: form.transaction_type,
      location: form.location,
      is_foreign_transaction: form.is_foreign_transaction,
    };
    if (form.merchant_category) payload.merchant_category = form.merchant_category;
    if (form.account_age_days) payload.account_age_days = Number(form.account_age_days);
    if (form.customer_avg_amount_30d) payload.customer_avg_amount_30d = Number(form.customer_avg_amount_30d);
    if (form.num_transactions_last_24h) payload.num_transactions_last_24h = Number(form.num_transactions_last_24h);

    setSubmitting(true);
    setError(null);
    setResult(null);
    try {
      const response = await api.predict(payload);
      setResult(response);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Prediction failed. Please try again.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <AppShell title="Single transaction" description="Score one transaction and see what drove the result.">
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <form onSubmit={handleSubmit} className="space-y-4 border border-line bg-panel p-5">
          <div className="grid grid-cols-2 gap-4">
            <Field label="Amount" required>
              <input
                type="number"
                min="0"
                step="0.01"
                required
                value={form.amount}
                onChange={(e) => update("amount", e.target.value)}
                className="input"
                placeholder="2500"
              />
            </Field>
            <Field label="Transaction type" required>
              <select
                value={form.transaction_type}
                onChange={(e) => update("transaction_type", e.target.value)}
                className="input"
              >
                {TRANSACTION_TYPES.map((type) => (
                  <option key={type} value={type}>
                    {type}
                  </option>
                ))}
              </select>
            </Field>
          </div>

          <Field label="Location" required>
            <input
              type="text"
              required
              value={form.location}
              onChange={(e) => update("location", e.target.value)}
              className="input"
              placeholder="Delhi"
            />
          </Field>

          <Field label="Merchant category" hint="Optional">
            <input
              type="text"
              value={form.merchant_category}
              onChange={(e) => update("merchant_category", e.target.value)}
              className="input"
              placeholder="electronics"
            />
          </Field>

          <div className="grid grid-cols-2 gap-4">
            <Field label="Account age (days)" hint="Optional">
              <input
                type="number"
                min="0"
                value={form.account_age_days}
                onChange={(e) => update("account_age_days", e.target.value)}
                className="input"
              />
            </Field>
            <Field label="Transactions, last 24h" hint="Optional">
              <input
                type="number"
                min="0"
                value={form.num_transactions_last_24h}
                onChange={(e) => update("num_transactions_last_24h", e.target.value)}
                className="input"
              />
            </Field>
          </div>

          <Field label="Customer's typical amount (30d avg)" hint="Optional -- improves accuracy if known">
            <input
              type="number"
              min="0"
              step="0.01"
              value={form.customer_avg_amount_30d}
              onChange={(e) => update("customer_avg_amount_30d", e.target.value)}
              className="input"
            />
          </Field>

          <label className="flex items-center gap-2 text-sm text-ink-700">
            <input
              type="checkbox"
              checked={form.is_foreign_transaction}
              onChange={(e) => update("is_foreign_transaction", e.target.checked)}
              className="h-4 w-4 border-line"
            />
            Foreign transaction
          </label>

          {error && <ErrorState message={error} />}

          <button
            type="submit"
            disabled={submitting}
            className="w-full bg-ink-900 px-4 py-2.5 text-sm font-medium text-paper transition-opacity hover:opacity-90 disabled:opacity-50"
          >
            {submitting ? "Scoring\u2026" : "Score transaction"}
          </button>
        </form>

        <div>
          {!result && !submitting && (
            <div className="flex h-full items-center justify-center border border-dashed border-line px-5 py-10 text-center text-sm text-ink-600">
              Submit a transaction to see its risk assessment here.
            </div>
          )}
          {result && (
            <div className="space-y-4">
              <div className="border border-line bg-panel p-5">
                <div className="flex items-start justify-between gap-3">
                  <div>
                    <p className="text-xs uppercase tracking-wide text-ink-400">Prediction</p>
                    <p className="mt-1 text-2xl font-semibold text-ink-900">{titleCase(result.prediction)}</p>
                  </div>
                  <RiskBadge level={result.risk_level} />
                </div>
                <div className="mt-4 grid grid-cols-2 gap-4 border-t border-line pt-4 text-sm">
                  <div>
                    <p className="text-ink-600">Fraud probability</p>
                    <p className="font-mono text-lg text-ink-900">{formatPercent(result.fraud_probability)}</p>
                  </div>
                  <div>
                    <p className="text-ink-600">Transaction ID</p>
                    <p className="font-mono text-sm text-ink-900">{result.transaction_id}</p>
                  </div>
                </div>
                <p className="mt-4 border-t border-line pt-4 text-sm text-ink-700">{result.explanation_summary}</p>
                <p className="mt-2 text-xs text-ink-400">
                  Scored {formatDateTime(result.prediction_timestamp)} &middot; model {result.model_version}
                </p>
              </div>

              <div>
                <h3 className="mb-2 text-sm font-medium text-ink-900">Contributing factors</h3>
                <FactorList factors={result.important_factors} />
                <p className="mt-2 text-xs text-ink-400">
                  These are model-based risk indicators, not proof of fraud. Use them alongside your own review.
                </p>
              </div>
            </div>
          )}
        </div>
      </div>
    </AppShell>
  );
}

function Field({
  label,
  hint,
  required,
  children,
}: {
  label: string;
  hint?: string;
  required?: boolean;
  children: ReactNode;
}) {
  return (
    <label className="block">
      <span className="text-sm font-medium text-ink-700">
        {label}
        {required && <span className="text-alert"> *</span>}
      </span>
      {children}
      {hint && <span className="mt-1 block text-xs text-ink-400">{hint}</span>}
    </label>
  );
}
