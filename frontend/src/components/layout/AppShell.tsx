import type { ReactNode } from "react";
import Sidebar from "./Sidebar";

export default function AppShell({
  title,
  description,
  actions,
  children,
}: {
  title: string;
  description?: string;
  actions?: ReactNode;
  children: ReactNode;
}) {
  return (
    <div className="flex h-screen bg-paper">
      <Sidebar />
      <div className="flex-1 overflow-y-auto">
        <header className="flex items-start justify-between gap-4 border-b border-line px-8 py-6">
          <div>
            <h1 className="text-2xl font-semibold text-ink-900">{title}</h1>
            {description && <p className="mt-1 text-sm text-ink-600">{description}</p>}
          </div>
          {actions && <div className="flex-shrink-0">{actions}</div>}
        </header>
        <main className="px-8 py-6">{children}</main>
      </div>
    </div>
  );
}
