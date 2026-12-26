import { useEffect, useState } from "react";
import Header from "../components/Header";
import ChatWindow from "../components/ChatWindow";
import ChatInput from "../components/ChatInput";
import ErrorMessage from "../components/ErrorMessage";
import {
  getApiStatus,
  sendChatMessage,
  resetChatSession,
} from "../services/api";

function createSessionId() {
  return `session_${Date.now()}`;
}

export default function SupportPage() {
  const [conversationId, setConversationId] = useState(createSessionId);
  const [messages, setMessages] = useState([]);
  const [isLoading, setIsLoading] = useState(false);
  const [errorMessage, setErrorMessage] = useState("");
  const [backendStatus, setBackendStatus] = useState("checking");

  useEffect(() => {
    let active = true;
    getApiStatus()
      .then((status) => {
        if (active) {
          setBackendStatus(status.status === "ok" ? "online" : "degraded");
        }
      })
      .catch(() => {
        if (active) setBackendStatus("offline");
      });
    return () => {
      active = false;
    };
  }, []);

  async function handleSendQuestion(question) {
    setErrorMessage("");

    // Show user message right away
    setMessages((prev) => [...prev, { role: "user", content: question }]);
    setIsLoading(true);

    try {
      const response = await sendChatMessage(question, conversationId);

      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: response.answer,
          sources: response.sources || [],
          grounded: response.grounded,
        },
      ]);
    } catch (error) {
      setErrorMessage(error.message || "Could not reach the server. Please try again.");
    } finally {
      setIsLoading(false);
    }
  }

  async function handleReset() {
    try {
      await resetChatSession(conversationId);
    } catch {
      // Even if backend reset fails, still start a fresh local session ID
    }
    setConversationId(createSessionId());
    setMessages([]);
    setErrorMessage("");
  }

  return (
    <div className="app-shell">
      <div className="chat-container">
        <Header
          onReset={handleReset}
          hasMessages={messages.length > 0}
          backendStatus={backendStatus}
        />
        <ErrorMessage message={errorMessage} onDismiss={() => setErrorMessage("")} />
        <ChatWindow
          messages={messages}
          isLoading={isLoading}
          onSelectQuestion={handleSendQuestion}
        />
        <ChatInput onSend={handleSendQuestion} disabled={isLoading} />
      </div>
    </div>
  );
}
