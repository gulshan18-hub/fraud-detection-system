import type { RiskLevel } from "../api/types";

const STYLES: Record<RiskLevel, string> = {
  LOW: "bg-safe-bg text-safe",
  MEDIUM: "bg-watch-bg text-watch",
  HIGH: "bg-alert-bg text-alert",
};

const LABELS: Record<RiskLevel, string> = {
  LOW: "Low risk",
  MEDIUM: "Suspicious",
  HIGH: "High risk",
};

export default function RiskBadge({ level, compact = false }: { level: RiskLevel; compact?: boolean }) {
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full font-medium ${STYLES[level]} ${
        compact ? "px-2 py-0.5 text-xs" : "px-3 py-1 text-sm"
      }`}
    >
      <span className="h-1.5 w-1.5 rounded-full bg-current" aria-hidden="true" />
      {LABELS[level]}
    </span>
  );
}
