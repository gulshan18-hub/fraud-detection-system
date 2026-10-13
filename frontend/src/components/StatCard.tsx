import type { ReactNode } from "react";

interface StatCardProps {
  label: string;
  value: string;
  hint?: string;
  tone?: "neutral" | "safe" | "watch" | "alert";
}

const TONE_TEXT: Record<NonNullable<StatCardProps["tone"]>, string> = {
  neutral: "text-ink-900",
  safe: "text-safe",
  watch: "text-watch",
  alert: "text-alert",
};

export default function StatCard({ label, value, hint, tone = "neutral" }: StatCardProps) {
  return (
    <div className="border border-line bg-panel px-5 py-4">
      <p className="text-sm text-ink-600">{label}</p>
      <p className={`mt-2 font-mono text-3xl font-medium ${TONE_TEXT[tone]}`}>{value}</p>
      {hint && <p className="mt-1 text-xs text-ink-400">{hint}</p>}
    </div>
  );
}

export function StatCardGrid({ children }: { children: ReactNode }) {
  return <div className="grid grid-cols-2 gap-4 md:grid-cols-4">{children}</div>;
}
