import { useEffect, useState } from "react";
import type { ReactNode } from "react";
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Cell,
} from "recharts";
import AppShell from "../components/layout/AppShell";
import { LoadingState, ErrorState } from "../components/AsyncStates";
import { api, ApiError } from "../api/client";
import type { AnalyticsResponse, ModelInfoResponse } from "../api/types";
import { formatPercent, titleCase } from "../lib/format";

const AXIS_TICK = { fontSize: 12, fill: "#4A5170" };

export default function Analytics() {
  const [analytics, setAnalytics] = useState<AnalyticsResponse | null>(null);
  const [modelInfo, setModelInfo] = useState<ModelInfoResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = () => {
    setLoading(true);
    setError(null);
    Promise.all([api.analytics(90), api.modelInfo()])
      .then(([a, m]) => {
        setAnalytics(a);
        setModelInfo(m);
      })
      .catch((err) => setError(err instanceof ApiError ? err.message : "Failed to load analytics."))
      .finally(() => setLoading(false));
  };

  useEffect(load, []);

  return (
    <AppShell title="Analytics" description="Fraud patterns across transaction type, probability, and model drivers.">
      {loading && <LoadingState label="Loading analytics\u2026" />}
      {error && <ErrorState message={error} onRetry={load} />}

      {!loading && !error && analytics && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <Panel title="Fraud rate by transaction type">
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={analytics.by_transaction_type} margin={{ left: -10 }}>
                  <CartesianGrid stroke="#DCDFE8" vertical={false} />
                  <XAxis
                    dataKey="transaction_type"
                    tick={AXIS_TICK}
                    axisLine={{ stroke: "#DCDFE8" }}
                    tickLine={false}
                    tickFormatter={(v: string) => titleCase(v)}
                  />
                  <YAxis tick={AXIS_TICK} axisLine={false} tickLine={false} tickFormatter={(v: number) => `${(v * 100).toFixed(0)}%`} />
                  <Tooltip
                    contentStyle={{ border: "1px solid #DCDFE8", borderRadius: 0, fontSize: 13 }}
                    formatter={(value: number) => formatPercent(value)}
                  />
                  <Bar dataKey="fraud_rate" radius={[2, 2, 0, 0]}>
                    {analytics.by_transaction_type.map((entry) => (
                      <Cell key={entry.transaction_type} fill={entry.fraud_rate > 0.05 ? "#C4344A" : "#8890AC"} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </Panel>

          <Panel title="Fraud probability distribution">
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={analytics.probability_distribution} margin={{ left: -10 }}>
                  <CartesianGrid stroke="#DCDFE8" vertical={false} />
                  <XAxis dataKey="bucket" tick={{ ...AXIS_TICK, fontSize: 10 }} axisLine={{ stroke: "#DCDFE8" }} tickLine={false} />
                  <YAxis tick={AXIS_TICK} axisLine={false} tickLine={false} />
                  <Tooltip contentStyle={{ border: "1px solid #DCDFE8", borderRadius: 0, fontSize: 13 }} />
                  <Bar dataKey="count" fill="#12172B" radius={[2, 2, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </Panel>

          <Panel title="Legitimate vs. suspicious vs. fraudulent">
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  layout="vertical"
                  data={[
                    { name: "Legitimate", value: analytics.summary.legitimate_count },
                    { name: "Suspicious", value: analytics.summary.suspicious_count },
                    { name: "Fraudulent", value: analytics.summary.fraudulent_count },
                  ]}
                  margin={{ left: 10 }}
                >
                  <CartesianGrid stroke="#DCDFE8" horizontal={false} />
                  <XAxis type="number" tick={AXIS_TICK} axisLine={false} tickLine={false} />
                  <YAxis type="category" dataKey="name" tick={AXIS_TICK} axisLine={false} tickLine={false} width={90} />
                  <Tooltip contentStyle={{ border: "1px solid #DCDFE8", borderRadius: 0, fontSize: 13 }} />
                  <Bar dataKey="value" radius={[0, 2, 2, 0]}>
                    {["#1E8E6E", "#B7791F", "#C4344A"].map((color) => (
                      <Cell key={color} fill={color} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </Panel>

          <Panel title="Global feature importance">
            {modelInfo && modelInfo.global_feature_importance.length > 0 ? (
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    layout="vertical"
                    data={modelInfo.global_feature_importance.slice(0, 8).map((f) => ({
                      name: titleCase(f.feature),
                      value: f.importance,
                    }))}
                    margin={{ left: 20 }}
                  >
                    <CartesianGrid stroke="#DCDFE8" horizontal={false} />
                    <XAxis type="number" tick={AXIS_TICK} axisLine={false} tickLine={false} />
                    <YAxis type="category" dataKey="name" tick={{ ...AXIS_TICK, fontSize: 11 }} axisLine={false} tickLine={false} width={140} />
                    <Tooltip contentStyle={{ border: "1px solid #DCDFE8", borderRadius: 0, fontSize: 13 }} />
                    <Bar dataKey="value" fill="#12172B" radius={[0, 2, 2, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <p className="py-8 text-center text-sm text-ink-600">No feature importance data available.</p>
            )}
          </Panel>
        </div>
      )}
    </AppShell>
  );
}

function Panel({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className="border border-line bg-panel p-5">
      <h2 className="font-medium text-ink-900">{title}</h2>
      <div className="mt-4">{children}</div>
    </div>
  );
}
