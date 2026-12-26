import { useState } from "react";

export default function SourceReferences({ sources }) {
  const [expanded, setExpanded] = useState(true);

  if (!sources || sources.length === 0) {
    return null;
  }

  return (
    <div className="sources-box">
      <button
        type="button"
        className="sources-toggle"
        onClick={() => setExpanded((prev) => !prev)}
      >
        <span>Sources ({sources.length})</span>
        <span>{expanded ? "Hide" : "Show"}</span>
      </button>

      {expanded && (
        <div className="sources-list">
          {sources.map((source, index) => (
            <div key={`${source.document}-${source.page}-${index}`} className="source-card">
              <div className="source-top">
                <strong className="source-doc">{source.document}</strong>
                <span className="source-meta">
                  Page {source.page}
                  {typeof source.relevance_score === "number" && source.relevance_score > 0
                    ? ` · Match ${Math.round(source.relevance_score * 100)}%`
                    : ""}
                </span>
              </div>
              <div className="source-section">{source.section}</div>
              {source.policy_clause && (
                <div className="source-clause">Clause: {source.policy_clause}</div>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
