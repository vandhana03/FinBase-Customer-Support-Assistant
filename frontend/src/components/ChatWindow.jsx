import { useEffect, useRef } from "react";
import ChatMessage from "./ChatMessage";
import LoadingIndicator from "./LoadingIndicator";
import SuggestedQuestions from "./SuggestedQuestions";

export default function ChatWindow({ messages, isLoading, onSelectQuestion }) {
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isLoading]);

  return (
    <main className="chat-window">
      {messages.length === 0 ? (
        <SuggestedQuestions onSelectQuestion={onSelectQuestion} />
      ) : (
        <div className="messages-container">
          {messages.map((msg, index) => (
            <ChatMessage key={index} message={msg} />
          ))}
          {isLoading && <LoadingIndicator />}
          <div ref={bottomRef} />
        </div>
      )}
    </main>
  );
}
