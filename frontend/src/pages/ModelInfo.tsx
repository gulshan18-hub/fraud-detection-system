import { useEffect, useState } from "react";
import AppShell from "../components/layout/AppShell";
import { LoadingState, ErrorState } from "../components/AsyncStates";
import { api, ApiError } from "../api/client";
import type { ModelInfoResponse } from "../api/types";
import { formatDateTime, titleCase } from "../lib/format";

const METRIC_LABELS: Record<string, string> = {
  accuracy: "Accuracy",
  precision: "Precision",
  recall: "Recall",
  f1: "F1 score",
  roc_auc: "ROC-AUC",
  pr_auc: "PR-AUC",
};

export default function ModelInfo() {
  const [info, setInfo] = useState<ModelInfoResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = () => {
    setLoading(true);
    setError(null);
    api
      .modelInfo()
      .then(setInfo)
      .catch((err) => setError(err instanceof ApiError ? err.message : "Failed to load model information."))
      .finally(() => setLoading(false));
  };

  useEffect(load, []);

  return (
    <AppShell title="Model information" description="What's currently deployed, and how it was evaluated.">
      {loading && <LoadingState label="Loading model information\u2026" />}
      {error && <ErrorState message={error} onRetry={load} />}

      {!loading && !error && info && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <div className="border border-line bg-panel p-5">
            <h2 className="font-medium text-ink-900">Model</h2>
            <dl className="mt-4 divide-y divide-line text-sm">
              <Row label="Name" value={titleCase(info.model_name)} />
              <Row label="Version" value={info.model_version} mono />
              <Row label="Trained at" value={formatDateTime(info.trained_at)} mono />
              <Row label="Feature count" value={String(info.features.length)} mono />
            </dl>

            <h3 className="mt-6 text-xs font-medium uppercase tracking-wide text-ink-400">Risk thresholds</h3>
            <dl className="mt-2 divide-y divide-line text-sm">
              {Object.entries(info.risk_thresholds).map(([key, value]) => (
                <Row key={key} label={titleCase(key)} value={typeof value === "number" ? value.toFixed(2) : String(value)} mono />
              ))}
            </dl>

            <h3 className="mt-6 text-xs font-medium uppercase tracking-wide text-ink-400">Features used</h3>
            <div className="mt-2 flex flex-wrap gap-1.5">
              {info.features.map((f) => (
                <span key={f} className="border border-line px-2 py-0.5 font-mono text-xs text-ink-700">
                  {f}
                </span>
              ))}
            </div>
          </div>

          <div className="border border-line bg-panel p-5">
            <h2 className="font-medium text-ink-900">Held-out test metrics</h2>
            <p className="mt-1 text-xs text-ink-400">
              Measured on data the model never trained on. See the ML pipeline&rsquo;s model_comparison.md for how this
              model was selected against alternatives.
            </p>
            <dl className="mt-4 divide-y divide-line text-sm">
              {Object.entries(info.test_metrics)
                .filter(([key]) => key !== "confusion_matrix")
                .map(([key, value]) => (
                  <Row
                    key={key}
                    label={METRIC_LABELS[key] ?? titleCase(key)}
                    value={typeof value === "number" ? value.toFixed(4) : JSON.stringify(value)}
                    mono
                  />
                ))}
            </dl>

            {Array.isArray(info.test_metrics.confusion_matrix) && (
              <>
                <h3 className="mt-6 text-xs font-medium uppercase tracking-wide text-ink-400">Confusion matrix</h3>
                <p className="mt-1 text-xs text-ink-400">Rows: actual (legitimate, fraud) &middot; Columns: predicted</p>
                <table className="mt-2 w-auto border border-line font-mono text-sm">
                  <tbody>
                    {(info.test_metrics.confusion_matrix as number[][]).map((row, i) => (
                      <tr key={i}>
                        {row.map((cell, j) => (
                          <td key={j} className="border border-line px-4 py-2 text-center text-ink-900">
                            {cell}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </>
            )}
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
