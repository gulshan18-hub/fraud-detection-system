import { NavLink } from "react-router-dom";
import type { ComponentType, SVGProps } from "react";
import {
  IconDashboard,
  IconSearch,
  IconUpload,
  IconHistory,
  IconChart,
  IconInfo,
  IconShield,
} from "../icons";

interface NavItem {
  to: string;
  label: string;
  icon: ComponentType<SVGProps<SVGSVGElement>>;
}

const NAV_ITEMS: NavItem[] = [
  { to: "/", label: "Dashboard", icon: IconDashboard },
  { to: "/predict", label: "Single transaction", icon: IconSearch },
  { to: "/batch", label: "Batch prediction", icon: IconUpload },
  { to: "/transactions", label: "Transaction history", icon: IconHistory },
  { to: "/analytics", label: "Analytics", icon: IconChart },
  { to: "/model", label: "Model information", icon: IconInfo },
];

export default function Sidebar() {
  return (
    <aside className="flex h-full w-64 flex-shrink-0 flex-col bg-ink-900 text-ink-400">
      <div className="flex items-center gap-2 px-6 py-6">
        <IconShield className="h-6 w-6 text-paper" aria-hidden="true" />
        <div className="leading-tight">
          <p className="font-medium text-paper">Fraud Console</p>
          <p className="text-xs text-ink-400">Transaction risk monitoring</p>
        </div>
      </div>

      <nav className="flex-1 space-y-0.5 px-3">
        {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
          <NavLink
            key={to}
            to={to}
            end={to === "/"}
            className={({ isActive }) =>
              `flex items-center gap-3 rounded px-3 py-2 text-sm transition-colors ${
                isActive ? "bg-ink-700 text-paper" : "text-ink-400 hover:bg-ink-700/50 hover:text-paper"
              }`
            }
          >
            <Icon className="h-4 w-4 flex-shrink-0" aria-hidden="true" />
            {label}
          </NavLink>
        ))}
      </nav>

      <div className="border-t border-ink-700 px-6 py-4 text-xs text-ink-400">
        <p>Model-based risk signals. Review, don&rsquo;t auto-decide.</p>
      </div>
    </aside>
  );
}
