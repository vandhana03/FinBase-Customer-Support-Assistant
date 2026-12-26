/**
 * api.js - Simple helper to communicate with the FastAPI backend.
 */

const configuredApiUrl = import.meta.env.VITE_API_BASE_URL || "";
const isLocalDevelopment =
  typeof window !== "undefined" &&
  ["localhost", "127.0.0.1", "::1"].includes(window.location.hostname) &&
  window.location.port !== "80" &&
  window.location.port !== "";

const API_BASE_URL = configuredApiUrl
  ? configuredApiUrl.replace(/\/$/, "")
  : isLocalDevelopment
    ? "http://127.0.0.1:8000"
    : "";

export async function sendChatMessage(question, conversationId) {
  const response = await fetch(`${API_BASE_URL}/api/chat`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      question,
      conversation_id: conversationId,
    }),
  });

  const data = await response.json().catch(() => ({}));

  if (!response.ok) {
    throw new Error(
      data.detail || "Something went wrong while contacting FinBase Support."
    );
  }

  return data;
}

export async function resetChatSession(conversationId) {
  const response = await fetch(`${API_BASE_URL}/api/reset`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ conversation_id: conversationId }),
  });

  if (!response.ok) {
    throw new Error("Could not reset the conversation.");
  }

  return response.json();
}

export async function getApiStatus() {
  const response = await fetch(`${API_BASE_URL}/api/status`, {
    method: "GET",
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(data.detail || "Could not reach the backend.");
  }
  return data;
}
