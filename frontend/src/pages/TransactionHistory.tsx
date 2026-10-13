import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import AppShell from "../components/layout/AppShell";
import RiskBadge from "../components/RiskBadge";
import { LoadingState, ErrorState, EmptyState } from "../components/AsyncStates";
import { api, ApiError } from "../api/client";
import type { PaginatedTransactions, Prediction, RiskLevel } from "../api/types";
import { formatCurrency, formatDateTime, titleCase } from "../lib/format";

const PAGE_SIZE = 15;

export default function TransactionHistory() {
  const navigate = useNavigate();
  const [data, setData] = useState<PaginatedTransactions | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [page, setPage] = useState(1);
  const [search, setSearch] = useState("");
  const [riskLevel, setRiskLevel] = useState<RiskLevel | "">("");
  const [prediction, setPrediction] = useState<Prediction | "">("");
  const [dateFrom, setDateFrom] = useState("");
  const [dateTo, setDateTo] = useState("");

  useEffect(() => {
    setLoading(true);
    setError(null);
    api
      .listTransactions({
        page,
        page_size: PAGE_SIZE,
        search: search || undefined,
        risk_level: riskLevel || undefined,
        prediction: prediction || undefined,
        date_from: dateFrom ? new Date(dateFrom).toISOString() : undefined,
        date_to: dateTo ? new Date(dateTo).toISOString() : undefined,
      })
      .then(setData)
      .catch((err) => setError(err instanceof ApiError ? err.message : "Failed to load transactions."))
      .finally(() => setLoading(false));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [page, search, riskLevel, prediction, dateFrom, dateTo]);

  const totalPages = data ? Math.max(1, Math.ceil(data.total / PAGE_SIZE)) : 1;

  const resetToFirstPage = <T,>(setter: (v: T) => void) => (value: T) => {
    setPage(1);
    setter(value);
  };

  return (
    <AppShell title="Transaction history" description="Search, filter, and review every scored transaction.">
      <div className="space-y-4">
        <div className="flex flex-wrap items-end gap-3 border border-line bg-panel p-4">
          <label className="flex-1 min-w-[200px]">
            <span className="text-xs font-medium text-ink-600">Search</span>
            <input
              type="text"
              placeholder="Transaction ID or location"
              value={search}
              onChange={(e) => resetToFirstPage(setSearch)(e.target.value)}
              className="input"
            />
          </label>
          <label>
            <span className="text-xs font-medium text-ink-600">Risk level</span>
            <select
              value={riskLevel}
              onChange={(e) => resetToFirstPage(setRiskLevel)(e.target.value as RiskLevel | "")}
              className="input"
            >
              <option value="">All</option>
              <option value="LOW">Low</option>
              <option value="MEDIUM">Suspicious</option>
              <option value="HIGH">High</option>
            </select>
          </label>
          <label>
            <span className="text-xs font-medium text-ink-600">Prediction</span>
            <select
              value={prediction}
              onChange={(e) => resetToFirstPage(setPrediction)(e.target.value as Prediction | "")}
              className="input"
            >
              <option value="">All</option>
              <option value="legitimate">Legitimate</option>
              <option value="suspicious">Suspicious</option>
              <option value="fraudulent">Fraudulent</option>
            </select>
          </label>
          <label>
            <span className="text-xs font-medium text-ink-600">From</span>
            <input type="date" value={dateFrom} onChange={(e) => resetToFirstPage(setDateFrom)(e.target.value)} className="input" />
          </label>
          <label>
            <span className="text-xs font-medium text-ink-600">To</span>
            <input type="date" value={dateTo} onChange={(e) => resetToFirstPage(setDateTo)(e.target.value)} className="input" />
          </label>
        </div>

        {loading && <LoadingState label="Loading transactions\u2026" />}
        {error && <ErrorState message={error} />}

        {!loading && !error && data && (
          <div className="border border-line bg-panel">
            {data.items.length === 0 ? (
              <EmptyState title="No transactions match these filters" description="Try widening your search or clearing filters." />
            ) : (
              <table>
                <thead>
                  <tr className="border-b border-line text-left text-xs text-ink-600">
                    <th className="px-5 py-2 font-medium">Transaction</th>
                    <th className="px-5 py-2 font-medium">Type</th>
                    <th className="px-5 py-2 font-medium">Location</th>
                    <th className="px-5 py-2 font-medium">Amount</th>
                    <th className="px-5 py-2 font-medium">Risk</th>
                    <th className="px-5 py-2 font-medium">Time</th>
                  </tr>
                </thead>
                <tbody>
                  {data.items.map((t) => (
                    <tr
                      key={t.id}
                      onClick={() => navigate(`/transactions/${t.transaction_id}`)}
                      className="cursor-pointer border-b border-line last:border-0 hover:bg-paper"
                    >
                      <td className="px-5 py-3 font-mono text-sm text-ink-900">{t.transaction_id}</td>
                      <td className="px-5 py-3 text-sm text-ink-600">{titleCase(t.transaction_type)}</td>
                      <td className="px-5 py-3 text-sm text-ink-600">{t.location}</td>
                      <td className="px-5 py-3 font-mono text-sm text-ink-900">{formatCurrency(t.amount)}</td>
                      <td className="px-5 py-3">
                        <RiskBadge level={t.risk_level} compact />
                      </td>
                      <td className="px-5 py-3 text-sm text-ink-600">{formatDateTime(t.created_at)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}

            <div className="flex items-center justify-between border-t border-line px-5 py-3 text-sm text-ink-600">
              <span>
                {data.total.toLocaleString()} transaction{data.total === 1 ? "" : "s"}
              </span>
              <div className="flex items-center gap-2">
                <button
                  onClick={() => setPage((p) => Math.max(1, p - 1))}
                  disabled={page <= 1}
                  className="border border-line px-3 py-1 disabled:opacity-40"
                >
                  Previous
                </button>
                <span className="font-mono text-xs">
                  {page} / {totalPages}
                </span>
                <button
                  onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                  disabled={page >= totalPages}
                  className="border border-line px-3 py-1 disabled:opacity-40"
                >
                  Next
                </button>
              </div>
            </div>
          </div>
        )}
      </div>
    </AppShell>
  );
}
