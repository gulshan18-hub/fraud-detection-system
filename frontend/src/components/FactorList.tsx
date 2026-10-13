import type { ContributingFactor } from "../api/types";

const DOT_COLOR: Record<ContributingFactor["contribution"], string> = {
  High: "bg-alert",
  Medium: "bg-watch",
  Low: "bg-ink-400",
};

const ARROW: Record<ContributingFactor["direction"], string> = {
  increases_risk: "\u2191",
  decreases_risk: "\u2193",
};

export default function FactorList({ factors }: { factors: ContributingFactor[] }) {
  if (factors.length === 0) {
    return <p className="text-sm text-ink-600">No contributing factors were returned for this prediction.</p>;
  }

  return (
    <ul className="divide-y divide-line border border-line">
      {factors.map((factor, index) => (
        <li key={index} className="flex items-start gap-3 px-4 py-3">
          <span className={`mt-1.5 h-2 w-2 flex-shrink-0 rounded-full ${DOT_COLOR[factor.contribution]}`} aria-hidden="true" />
          <div className="min-w-0 flex-1">
            <div className="flex items-baseline justify-between gap-2">
              <p className="font-medium text-ink-900">{factor.feature}</p>
              <span className="flex-shrink-0 font-mono text-xs text-ink-600">
                {factor.contribution} {ARROW[factor.direction]}
              </span>
            </div>
            {factor.detail && <p className="mt-0.5 text-sm text-ink-600">{factor.detail}</p>}
          </div>
        </li>
      ))}
    </ul>
  );
}
