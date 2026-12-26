export default function LoadingIndicator() {
  return (
    <div className="message-row assistant-row">
      <div className="message-bubble assistant-bubble loading-bubble">
        <div className="message-label">FinBase Assistant</div>
        <div className="loading-dots">
          <span />
          <span />
          <span />
          <span className="loading-text">Searching knowledge base...</span>
        </div>
      </div>
    </div>
  );
}
