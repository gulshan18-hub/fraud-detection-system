export function LoadingState({ label = "Loading\u2026" }: { label?: string }) {
  return (
    <div className="flex items-center gap-3 border border-line bg-panel px-5 py-8 text-sm text-ink-600">
      <span className="h-4 w-4 flex-shrink-0 animate-spin rounded-full border-2 border-ink-300 border-t-ink-900" />
      {label}
    </div>
  );
}

export function ErrorState({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div className="border border-alert/30 bg-alert-bg px-5 py-4 text-sm text-alert">
      <p className="font-medium">Something went wrong</p>
      <p className="mt-1 text-alert/90">{message}</p>
      {onRetry && (
        <button
          onClick={onRetry}
          className="mt-3 border border-alert/40 px-3 py-1.5 text-xs font-medium text-alert hover:bg-alert/10"
        >
          Try again
        </button>
      )}
    </div>
  );
}

export function EmptyState({ title, description }: { title: string; description?: string }) {
  return (
    <div className="border border-dashed border-line px-5 py-10 text-center">
      <p className="font-medium text-ink-900">{title}</p>
      {description && <p className="mt-1 text-sm text-ink-600">{description}</p>}
    </div>
  );
}
