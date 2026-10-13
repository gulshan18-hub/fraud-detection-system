import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  PieChart,
  Pie,
  Cell,
} from "recharts";
import AppShell from "../components/layout/AppShell";
import StatCard, { StatCardGrid } from "../components/StatCard";
import RiskBadge from "../components/RiskBadge";
import { LoadingState, ErrorState, EmptyState } from "../components/AsyncStates";
import { api, ApiError } from "../api/client";
import type { AnalyticsResponse, TransactionRecordOut } from "../api/types";
import { formatCurrency, formatDateTime, titleCase } from "../lib/format";

const RISK_COLORS: Record<string, string> = { LOW: "#1E8E6E", MEDIUM: "#B7791F", HIGH: "#C4344A" };

export default function Dashboard() {
  const [analytics, setAnalytics] = useState<AnalyticsResponse | null>(null);
  const [recent, setRecent] = useState<TransactionRecordOut[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  const load = () => {
    setLoading(true);
    setError(null);
    Promise.all([api.analytics(30), api.listTransactions({ page: 1, page_size: 6 })])
      .then(([analyticsData, transactionsData]) => {
        setAnalytics(analyticsData);
        setRecent(transactionsData.items);
      })
      .catch((err) => setError(err instanceof ApiError ? err.message : "Failed to load dashboard data."))
      .finally(() => setLoading(false));
  };

  useEffect(load, []);

  return (
    <AppShell title="Dashboard" description="Live view of transaction risk across the platform.">
      {loading && <LoadingState label="Loading dashboard\u2026" />}
      {error && <ErrorState message={error} onRetry={load} />}

      {!loading && !error && analytics && (
        <div className="space-y-8">
          <StatCardGrid>
            <StatCard label="Total transactions" value={analytics.summary.total_transactions.toLocaleString()} />
            <StatCard
              label="Fraud detected"
              value={analytics.summary.fraudulent_count.toLocaleString()}
              tone="alert"
            />
            <StatCard
              label="Suspicious"
              value={analytics.summary.suspicious_count.toLocaleString()}
              tone="watch"
            />
            <StatCard
              label="Fraud rate"
              value={`${analytics.summary.fraud_percentage.toFixed(1)}%`}
              hint="of all transactions"
            />
          </StatCardGrid>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
            <div className="border border-line bg-panel p-5 lg:col-span-2">
              <h2 className="font-medium text-ink-900">Transaction volume, last 30 days</h2>
              <div className="mt-4 h-64">
                {analytics.trend.length === 0 ? (
                  <EmptyState title="No trend data yet" description="Predictions will appear here once transactions are scored." />
                ) : (
                  <ResponsiveContainer width="100%" height="100%">
                    <AreaChart data={analytics.trend} margin={{ left: -20, right: 10 }}>
                      <defs>
                        <linearGradient id="totalFill" x1="0" y1="0" x2="0" y2="1">
                          <stop offset="0%" stopColor="#12172B" stopOpacity={0.15} />
                          <stop offset="100%" stopColor="#12172B" stopOpacity={0} />
                        </linearGradient>
                      </defs>
                      <CartesianGrid stroke="#DCDFE8" vertical={false} />
                      <XAxis
                        dataKey="date"
                        tick={{ fontSize: 12, fill: "#4A5170" }}
                        tickFormatter={(value: string) => value.slice(5)}
                        axisLine={{ stroke: "#DCDFE8" }}
                        tickLine={false}
                      />
                      <YAxis tick={{ fontSize: 12, fill: "#4A5170" }} axisLine={false} tickLine={false} width={32} />
                      <Tooltip
                        contentStyle={{ border: "1px solid #DCDFE8", borderRadius: 0, fontSize: 13 }}
                        labelFormatter={(value) => `Date: ${value}`}
                      />
                      <Area type="monotone" dataKey="total" name="Total" stroke="#12172B" fill="url(#totalFill)" strokeWidth={2} />
                      <Area type="monotone" dataKey="fraudulent" name="Fraudulent" stroke="#C4344A" fill="none" strokeWidth={2} />
                    </AreaChart>
                  </ResponsiveContainer>
                )}
              </div>
            </div>

            <div className="border border-line bg-panel p-5">
              <h2 className="font-medium text-ink-900">Risk distribution</h2>
              <div className="mt-4 h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <PieChart>
                    <Pie
                      data={[
                        { name: "Low", value: analytics.risk_distribution.LOW, key: "LOW" },
                        { name: "Suspicious", value: analytics.risk_distribution.MEDIUM, key: "MEDIUM" },
                        { name: "High", value: analytics.risk_distribution.HIGH, key: "HIGH" },
                      ]}
                      dataKey="value"
                      nameKey="name"
                      innerRadius={55}
                      outerRadius={85}
                      paddingAngle={2}
                    >
                      {["LOW", "MEDIUM", "HIGH"].map((key) => (
                        <Cell key={key} fill={RISK_COLORS[key]} />
                      ))}
                    </Pie>
                    <Tooltip contentStyle={{ border: "1px solid #DCDFE8", borderRadius: 0, fontSize: 13 }} />
                  </PieChart>
                </ResponsiveContainer>
              </div>
              <div className="mt-2 flex justify-center gap-4 text-xs text-ink-600">
                <span className="flex items-center gap-1.5"><span className="h-2 w-2 rounded-full bg-safe" />Low</span>
                <span className="flex items-center gap-1.5"><span className="h-2 w-2 rounded-full bg-watch" />Suspicious</span>
                <span className="flex items-center gap-1.5"><span className="h-2 w-2 rounded-full bg-alert" />High</span>
              </div>
            </div>
          </div>

          <div className="border border-line bg-panel">
            <div className="flex items-center justify-between border-b border-line px-5 py-4">
              <h2 className="font-medium text-ink-900">Recent transactions</h2>
              <Link to="/transactions" className="text-sm text-ink-600 underline hover:text-ink-900">
                View all
              </Link>
            </div>
            {recent.length === 0 ? (
              <EmptyState title="No transactions yet" description="Run a prediction to see it appear here." />
            ) : (
              <table>
                <thead>
                  <tr className="border-b border-line text-left text-xs text-ink-600">
                    <th className="px-5 py-2 font-medium">Transaction</th>
                    <th className="px-5 py-2 font-medium">Type</th>
                    <th className="px-5 py-2 font-medium">Amount</th>
                    <th className="px-5 py-2 font-medium">Risk</th>
                    <th className="px-5 py-2 font-medium">Time</th>
                  </tr>
                </thead>
                <tbody>
                  {recent.map((t) => (
                    <tr key={t.id} className="border-b border-line last:border-0">
                      <td className="px-5 py-3 font-mono text-sm text-ink-900">{t.transaction_id}</td>
                      <td className="px-5 py-3 text-sm text-ink-600">{titleCase(t.transaction_type)}</td>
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
          </div>
        </div>
      )}
    </AppShell>
  );
}
