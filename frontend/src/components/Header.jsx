export default function Header({ onReset, hasMessages, backendStatus = "checking" }) {
  const statusLabel =
    backendStatus === "online"
      ? "Online"
      : backendStatus === "degraded"
        ? "Knowledge base degraded"
        : backendStatus === "offline"
          ? "Offline"
          : "Checking";

  const statusClass =
    backendStatus === "online"
      ? "status-dot"
      : "status-dot status-dot-warning";

  return (
    <header className="header">
      <div className="header-brand">
        <div className="brand-badge">FB</div>
        <div>
          <h1 className="header-title">FinBase Support</h1>
          <p className="header-subtitle">
                <span className={statusClass} /> {statusLabel} &middot; AI-powered financial assistance
          </p>
        </div>
      </div>

      {hasMessages && (
        <button className="reset-btn" onClick={onReset} type="button">
          New Chat
        </button>
      )}
    </header>
  );
}
