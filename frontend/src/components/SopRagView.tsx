import { useState } from "react";
import { BookOpen, Search } from "lucide-react";
import { api } from "../api";
import type { RagAnswer } from "../types";

interface SopRagViewProps {
  onAuthError: () => void;
}

const SAMPLE_QUERIES = [
  "What is the maximum AGL altitude ceiling and when is human approval required?",
  "What are the Auto-RTH triggers for battery and RC/telemetry link loss?",
  "Can an operator override a No-Fly Zone violation?",
];

export function SopRagView({ onAuthError }: SopRagViewProps) {
  const [query, setQuery] = useState(SAMPLE_QUERIES[0]);
  const [topK, setTopK] = useState(5);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<RagAnswer | null>(null);

  const handleSearch = async () => {
    if (!query.trim()) return;
    setBusy(true);
    setError(null);
    try {
      const res = await api.querySops(query.trim(), topK);
      setResult(res);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      if (msg.toLowerCase().includes("x-api-key")) onAuthError();
      setError(msg);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="single-col">
      <div className="card">
        <div className="card-header">
          <h2>
            <BookOpen size={17} /> Aviation SOP &amp; Mission Memory RAG
          </h2>
          <span className="pill pill-neutral">Pinecone Serverless (65 SOPs)</span>
        </div>

        <div className="search-row">
          <input
            type="text"
            className="input-text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && handleSearch()}
            placeholder="Ask about aviation SOPs, ceilings, battery floors, or NFZ policy..."
          />
          <input
            type="number"
            min={1}
            max={10}
            className="input-text input-topk"
            value={topK}
            onChange={(e) => setTopK(Number(e.target.value) || 5)}
            title="Top K retrieved documents"
          />
          <button type="button" className="btn btn-primary" disabled={busy} onClick={handleSearch}>
            <Search size={15} /> Query SOPs
          </button>
        </div>

        <div className="chip-row">
          {SAMPLE_QUERIES.map((q) => (
            <button key={q} type="button" className="chip" onClick={() => setQuery(q)}>
              {q}
            </button>
          ))}
        </div>

        {error && <div className="alert-error">{error}</div>}
      </div>

      {result && (
        <div className="card">
          <div className="card-header">
            <h2>Grounded Answer</h2>
            <div className="chip-row">
              <span className={`pill ${result.abstained ? "pill-warn" : "pill-ok"}`}>
                {result.abstained ? "ABSTAINED" : "GROUNDED"}
              </span>
              <span className="pill pill-neutral mono">{result.latency_ms.toFixed(0)} ms</span>
            </div>
          </div>
          <p className="rag-answer">{result.answer}</p>

          <div className="meta-split">
            <div>
              <strong>Citations:</strong>{" "}
              {result.citations.length ? (
                result.citations.map((c) => (
                  <span key={c} className="pill pill-accent mono">
                    {c}
                  </span>
                ))
              ) : (
                <span className="muted">None</span>
              )}
            </div>
            <div>
              <strong>Retrieved sources:</strong>{" "}
              {result.retrieved_sources.map((s) => (
                <span key={s} className="pill pill-neutral mono">
                  {s}
                </span>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
