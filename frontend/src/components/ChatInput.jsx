import { useState } from "react";

export default function ChatInput({ onSend, disabled }) {
  const [inputValue, setInputValue] = useState("");
  const [validationError, setValidationError] = useState("");

  function handleSubmit(event) {
    event.preventDefault();
    const trimmed = inputValue.trim();

    if (!trimmed) {
      setValidationError("Please type a question before sending.");
      return;
    }

    setValidationError("");
    onSend(trimmed);
    setInputValue("");
  }

  return (
    <div className="chat-input-wrapper">
      {validationError && <p className="validation-text">{validationError}</p>}
      <form className="chat-input-form" onSubmit={handleSubmit}>
        <input
          type="text"
          className="chat-input"
          placeholder="Ask your question about FinBase policies..."
          value={inputValue}
          onChange={(e) => {
            setInputValue(e.target.value);
            if (validationError) setValidationError("");
          }}
          disabled={disabled}
        />
        <button type="submit" className="send-btn" disabled={disabled}>
          Send
        </button>
      </form>
    </div>
  );
}
