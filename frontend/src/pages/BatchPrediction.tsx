import { useRef, useState } from "react";
import type { ChangeEvent, DragEvent } from "react";
import AppShell from "../components/layout/AppShell";
import RiskBadge from "../components/RiskBadge";
import StatCard, { StatCardGrid } from "../components/StatCard";
import { ErrorState, EmptyState } from "../components/AsyncStates";
import { api, ApiError } from "../api/client";
import type { BatchPredictionSummary } from "../api/types";
import { formatCurrency, formatPercent, titleCase } from "../lib/format";

const MAX_SIZE_MB = 10;

export default function BatchPrediction() {
  const [file, setFile] = useState<File | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const [validationError, setValidationError] = useState<string | null>(null);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [result, setResult] = useState<BatchPredictionSummary | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const validateAndSetFile = (candidate: File | undefined) => {
    setResult(null);
    setSubmitError(null);
    if (!candidate) return;
    if (!candidate.name.toLowerCase().endsWith(".csv")) {
      setValidationError("Only .csv files are supported.");
      setFile(null);
      return;
    }
    if (candidate.size > MAX_SIZE_MB * 1024 * 1024) {
      setValidationError(`File exceeds the ${MAX_SIZE_MB} MB limit.`);
      setFile(null);
      return;
    }
    setValidationError(null);
    setFile(candidate);
  };

  const handleFileInput = (e: ChangeEvent<HTMLInputElement>) => validateAndSetFile(e.target.files?.[0]);

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragOver(false);
    validateAndSetFile(e.dataTransfer.files?.[0]);
  };

  const handleUpload = async () => {
    if (!file) return;
    setSubmitting(true);
    setSubmitError(null);
    try {
      const response = await api.predictBatch(file);
      setResult(response);
    } catch (err) {
      setSubmitError(err instanceof ApiError ? err.message : "Batch prediction failed.");
    } finally {
      setSubmitting(false);
    }
  };

  const downloadCsv = () => {
    if (!result) return;
    const header = "transaction_id,prediction,risk_level,fraud_probability,amount,transaction_type,location\n";
    const rows = result.results
      .map((r) =>
        [
          r.transaction_id,
          r.prediction,
          r.risk_level,
          r.fraud_probability,
          r.transaction_details.amount,
          r.transaction_details.transaction_type,
          r.transaction_details.location,
        ].join(",")
      )
      .join("\n");
    const blob = new Blob([header + rows], { type: "text/csv" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "batch_predictions.csv";
    link.click();
    URL.revokeObjectURL(url);
  };

  return (
    <AppShell title="Batch prediction" description="Upload a CSV of transactions to score them all at once.">
      <div className="space-y-6">
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragOver(true);
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={handleDrop}
          className={`border-2 border-dashed px-6 py-10 text-center transition-colors ${
            dragOver ? "border-ink-900 bg-ink-900/5" : "border-line bg-panel"
          }`}
        >
          <p className="text-sm text-ink-700">
            Drag and drop a CSV file here, or{" "}
            <button type="button" onClick={() => inputRef.current?.click()} className="font-medium text-ink-900 underline">
              browse
            </button>
          </p>
          <p className="mt-1 text-xs text-ink-400">
            Required columns: amount, transaction_type, location &middot; up to {MAX_SIZE_MB} MB
          </p>
          <input ref={inputRef} type="file" accept=".csv" onChange={handleFileInput} className="hidden" />

          {file && (
            <div className="mx-auto mt-4 flex max-w-sm items-center justify-between border border-line bg-paper px-3 py-2 text-left text-sm">
              <span className="truncate font-mono text-ink-900">{file.name}</span>
              <span className="ml-2 flex-shrink-0 text-xs text-ink-400">{(file.size / 1024).toFixed(0)} KB</span>
            </div>
          )}
        </div>

        {validationError && <ErrorState message={validationError} />}
        {submitError && <ErrorState message={submitError} onRetry={handleUpload} />}

        <button
          onClick={handleUpload}
          disabled={!file || submitting || !!validationError}
          className="bg-ink-900 px-5 py-2.5 text-sm font-medium text-paper transition-opacity hover:opacity-90 disabled:opacity-40"
        >
          {submitting ? "Scoring transactions\u2026" : "Run batch prediction"}
        </button>

        {result && (
          <div className="space-y-4">
            <StatCardGrid>
              <StatCard label="Total scored" value={result.total_transactions.toLocaleString()} />
              <StatCard label="Fraudulent" value={result.fraudulent_count.toLocaleString()} tone="alert" />
              <StatCard label="Suspicious" value={result.suspicious_count.toLocaleString()} tone="watch" />
              <StatCard label="Legitimate" value={result.legitimate_count.toLocaleString()} tone="safe" />
            </StatCardGrid>

            <div className="border border-line bg-panel">
              <div className="flex items-center justify-between border-b border-line px-5 py-4">
                <h2 className="font-medium text-ink-900">Results</h2>
                <button onClick={downloadCsv} className="border border-line px-3 py-1.5 text-xs font-medium text-ink-700 hover:bg-paper">
                  Download CSV
                </button>
              </div>
              {result.results.length === 0 ? (
                <EmptyState title="No rows scored" />
              ) : (
                <div className="max-h-96 overflow-y-auto">
                  <table>
                    <thead className="sticky top-0 bg-panel">
                      <tr className="border-b border-line text-left text-xs text-ink-600">
                        <th className="px-5 py-2 font-medium">Transaction</th>
                        <th className="px-5 py-2 font-medium">Type</th>
                        <th className="px-5 py-2 font-medium">Amount</th>
                        <th className="px-5 py-2 font-medium">Probability</th>
                        <th className="px-5 py-2 font-medium">Risk</th>
                      </tr>
                    </thead>
                    <tbody>
                      {result.results.map((r) => (
                        <tr key={r.transaction_id} className="border-b border-line last:border-0">
                          <td className="px-5 py-2.5 font-mono text-sm text-ink-900">{r.transaction_id}</td>
                          <td className="px-5 py-2.5 text-sm text-ink-600">{titleCase(r.transaction_details.transaction_type)}</td>
                          <td className="px-5 py-2.5 font-mono text-sm text-ink-900">{formatCurrency(r.transaction_details.amount)}</td>
                          <td className="px-5 py-2.5 font-mono text-sm text-ink-900">{formatPercent(r.fraud_probability)}</td>
                          <td className="px-5 py-2.5">
                            <RiskBadge level={r.risk_level} compact />
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </AppShell>
  );
}
