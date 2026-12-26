import SourceReferences from "./SourceReferences";

export default function ChatMessage({ message }) {
  const isUser = message.role === "user";

  return (
    <div className={`message-row ${isUser ? "user-row" : "assistant-row"}`}>
      <div className={`message-bubble ${isUser ? "user-bubble" : "assistant-bubble"}`}>
        <div className="message-label">
          {isUser ? "You" : "FinBase Assistant"}
          {!isUser && message.grounded === false && (
            <span className="ungrounded-badge">Not in knowledge base</span>
          )}
        </div>
        <p className="message-text">{message.content}</p>
        {!isUser && message.sources && message.sources.length > 0 && (
          <SourceReferences sources={message.sources} />
        )}
      </div>
    </div>
  );
}
