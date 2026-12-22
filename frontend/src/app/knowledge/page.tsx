
"use client";

import { FormEvent, useCallback, useEffect, useState } from "react";
import Link from "next/link";

const API_URL =
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

type KnowledgeStats = {
  collection: string;
  total_chunks: number;
  storage_directory: string;
};

type IndexResponse = {
  document_id: string;
  source: string;
  chunks_created: number;
  status: string;
};

type SearchResult = {
  id: string;
  content: string;
  metadata: Record<string, unknown>;
  distance: number;
};

type SearchResponse = {
  query: string;
  results: SearchResult[];
  total_results: number;
};

type IndexedDocument = {
  document_id: string;
  source: string;
  chunks_created: number;
};

function getErrorMessage(data: unknown): string {
  if (
    typeof data === "object" &&
    data !== null &&
    "detail" in data &&
    typeof data.detail === "string"
  ) {
    return data.detail;
  }

  return "The request could not be completed.";
}

export default function KnowledgePage() {
  const [stats, setStats] = useState<KnowledgeStats | null>(null);
  const [isLoadingStats, setIsLoadingStats] = useState(true);

  const [documentText, setDocumentText] = useState("");
  const [source, setSource] = useState("");
  const [documentId, setDocumentId] = useState("");

  const [isIndexing, setIsIndexing] = useState(false);
  const [indexedDocuments, setIndexedDocuments] = useState<
    IndexedDocument[]
  >([]);

  const [searchQuery, setSearchQuery] = useState("");
  const [searchResults, setSearchResults] = useState<SearchResult[]>([]);
  const [hasSearched, setHasSearched] = useState(false);
  const [isSearching, setIsSearching] = useState(false);

  const [deleteDocumentId, setDeleteDocumentId] = useState("");
  const [isDeleting, setIsDeleting] = useState(false);

  const [error, setError] = useState("");
  const [success, setSuccess] = useState("");

  const loadStats = useCallback(async () => {
    setIsLoadingStats(true);

    try {
      const response = await fetch(`${API_URL}/api/ai/knowledge/stats`);

      const data = await response.json();

      if (!response.ok) {
        throw new Error(getErrorMessage(data));
      }

      setStats(data as KnowledgeStats);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Could not retrieve knowledge statistics."
      );
    } finally {
      setIsLoadingStats(false);
    }
  }, []);

  useEffect(() => {
    void loadStats();
  }, [loadStats]);

  async function handleIndex(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();

    if (!documentText.trim() || !source.trim() || isIndexing) {
      return;
    }

    setIsIndexing(true);
    setError("");
    setSuccess("");

    try {
      const payload: {
        text: string;
        source: string;
        document_id?: string;
      } = {
        text: documentText.trim(),
        source: source.trim(),
      };

      if (documentId.trim()) {
        payload.document_id = documentId.trim();
      }

      const response = await fetch(`${API_URL}/api/ai/knowledge/index`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify(payload),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(getErrorMessage(data));
      }

      const result = data as IndexResponse;

      setIndexedDocuments((previous) => {
        const updated = previous.filter(
          (item) => item.document_id !== result.document_id
        );

        return [
          {
            document_id: result.document_id,
            source: result.source,
            chunks_created: result.chunks_created,
          },
          ...updated,
        ];
      });

      setSuccess(
        `Document indexed successfully. ${result.chunks_created} chunks created.`
      );

      setDocumentText("");
      setSource("");
      setDocumentId("");

      await loadStats();
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Document indexing failed."
      );
    } finally {
      setIsIndexing(false);
    }
  }

  async function handleSearch(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();

    if (!searchQuery.trim() || isSearching) {
      return;
    }

    setIsSearching(true);
    setError("");
    setSuccess("");
    setHasSearched(false);
    setSearchResults([]);

    try {
      const response = await fetch(`${API_URL}/api/ai/knowledge/search`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          query: searchQuery.trim(),
          n_results: 5,
        }),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(getErrorMessage(data));
      }

      const result = data as SearchResponse;

      setSearchResults(result.results);
      setHasSearched(true);

      if (result.total_results === 0) {
        setSuccess("No matching knowledge chunks were found.");
      }
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Knowledge search failed."
      );
    } finally {
      setIsSearching(false);
    }
  }

  async function handleDelete(
    event: FormEvent<HTMLFormElement>
  ) {
    event.preventDefault();

    const id = deleteDocumentId.trim();

    if (!id || isDeleting) {
      return;
    }

    const confirmed = window.confirm(
      `Are you sure you want to delete document "${id}" and all its chunks?`
    );

    if (!confirmed) {
      return;
    }

    setIsDeleting(true);
    setError("");
    setSuccess("");

    try {
      const response = await fetch(
        `${API_URL}/api/ai/knowledge/${encodeURIComponent(id)}`,
        {
          method: "DELETE",
        }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(getErrorMessage(data));
      }

      setIndexedDocuments((previous) =>
        previous.filter((item) => item.document_id !== id)
      );

      setDeleteDocumentId("");

      setSuccess(
        `Document deleted. ${data.chunks_deleted} chunks removed.`
      );

      await loadStats();
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Document deletion failed."
      );
    } finally {
      setIsDeleting(false);
    }
  }

  function clearNotifications() {
    setError("");
    setSuccess("");
  }

  return (
    <main className="min-h-screen bg-[#080b12] text-slate-100">

      {/* HEADER */}
      <header className="border-b border-white/10 bg-[#0b0f18]">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-5 py-5 md:px-8">

          <div className="flex items-center gap-3">
            <Link
              href="/"
              className="flex h-10 w-10 items-center justify-center rounded-xl border border-cyan-400/20 bg-cyan-400/10 text-xl text-cyan-300"
            >
              ⚡
            </Link>

            <div>
              <h1 className="font-semibold tracking-wide text-cyan-300">
                DevForge AI
              </h1>

              <p className="text-xs text-slate-500">
                Knowledge Intelligence
              </p>
            </div>
          </div>

          <Link
            href="/"
            style={{
              display: "inline-flex",
              alignItems: "center",
              padding: "7px 11px",
              border: "1px solid #155e75",
              borderRadius: 7,
              background: "rgba(8, 145, 178, 0.10)",
              color: "#67e8f9",
              fontSize: 11,
              fontWeight: 700,
              textDecoration: "none",
              whiteSpace: "nowrap",
            }}
          >
            &larr; Back to Home
          </Link>
        </div>
      </header>

      {/* MAIN CONTENT */}
      <div className="mx-auto max-w-7xl px-5 py-10 md:px-8">

        {/* PAGE INTRODUCTION */}
        <section className="mb-10">
          <div className="mb-3 flex items-center gap-2 text-xs font-semibold uppercase tracking-[0.2em] text-cyan-400">
            <span className="h-2 w-2 rounded-full bg-cyan-400" />
            Retrieval-Augmented Generation
          </div>

          <h2 className="text-3xl font-semibold tracking-tight md:text-4xl">
            Knowledge Base
          </h2>

          <p className="mt-3 max-w-2xl text-sm leading-7 text-slate-400">
            Manage your AI knowledge repository. Index technical
            documentation, retrieve relevant information through semantic
            search and provide your specialised AI agents with additional
            engineering context.
          </p>
        </section>

        {/* NOTIFICATIONS */}
        {error && (
          <div className="mb-6 flex items-start justify-between gap-4 rounded-xl border border-red-400/20 bg-red-400/[0.06] p-4">
            <div>
              <p className="text-sm font-medium text-red-300">
                Operation failed
              </p>

              <p className="mt-1 text-sm text-red-200/70">
                {error}
              </p>
            </div>

            <button
              onClick={clearNotifications}
              className="text-sm text-red-300"
            >
              ✕
            </button>
          </div>
        )}

        {success && (
          <div className="mb-6 flex items-start justify-between gap-4 rounded-xl border border-emerald-400/20 bg-emerald-400/[0.06] p-4">
            <div>
              <p className="text-sm font-medium text-emerald-300">
                Operation completed
              </p>

              <p className="mt-1 text-sm text-emerald-200/70">
                {success}
              </p>
            </div>

            <button
              onClick={clearNotifications}
              className="text-sm text-emerald-300"
            >
              ✕
            </button>
          </div>
        )}

        {/* STATISTICS */}
        <section className="mb-10 grid grid-cols-1 gap-4 sm:grid-cols-3">

          <div className="rounded-2xl border border-white/10 bg-[#0b0f18] p-5">
            <div className="flex items-center justify-between">
              <p className="text-xs font-medium uppercase tracking-wider text-slate-500">
                Total chunks
              </p>

              <span className="text-xl text-cyan-400">◈</span>
            </div>

            <p className="mt-4 text-3xl font-semibold text-slate-100">
              {isLoadingStats ? "..." : stats?.total_chunks ?? "—"}
            </p>

            <p className="mt-2 text-xs text-slate-500">
              Indexed knowledge segments
            </p>
          </div>

          <div className="rounded-2xl border border-white/10 bg-[#0b0f18] p-5">
            <div className="flex items-center justify-between">
              <p className="text-xs font-medium uppercase tracking-wider text-slate-500">
                Vector collection
              </p>

              <span className="text-xl text-cyan-400">◎</span>
            </div>

            <p className="mt-4 truncate text-xl font-semibold text-slate-100">
              {isLoadingStats ? "Loading..." : stats?.collection ?? "Unavailable"}
            </p>

            <p className="mt-2 text-xs text-slate-500">
              ChromaDB collection
            </p>
          </div>

          <div className="rounded-2xl border border-white/10 bg-[#0b0f18] p-5">
            <div className="flex items-center justify-between">
              <p className="text-xs font-medium uppercase tracking-wider text-slate-500">
                Knowledge engine
              </p>

              <span className="text-xl text-emerald-400">⌁</span>
            </div>

            <p className="mt-4 text-xl font-semibold text-emerald-300">
              {isLoadingStats ? "Checking..." : stats ? "Connected" : "Unavailable"}
            </p>

            <p className="mt-2 text-xs text-slate-500">
              Backend statistics connection
            </p>
          </div>
        </section>

        {/* INDEX AND SEARCH */}
        <section className="grid grid-cols-1 gap-6 lg:grid-cols-2">

          {/* DOCUMENT INDEXING */}
          <div className="rounded-2xl border border-white/10 bg-[#0b0f18] p-6">

            <div className="mb-6 flex items-center gap-3">
              <div className="flex h-11 w-11 items-center justify-center rounded-xl border border-cyan-400/20 bg-cyan-400/10 text-xl text-cyan-300">
                +
              </div>

              <div>
                <h3 className="font-semibold text-slate-100">
                  Index knowledge
                </h3>

                <p className="mt-1 text-xs text-slate-500">
                  Add technical knowledge to ChromaDB
                </p>
              </div>
            </div>

            <form onSubmit={handleIndex} className="space-y-4">

              <div>
                <label
                  htmlFor="source"
                  className="mb-2 block text-xs font-medium text-slate-400"
                >
                  Document source
                </label>

                <input
                  id="source"
                  type="text"
                  value={source}
                  onChange={(event) => setSource(event.target.value)}
                  placeholder="e.g. React Documentation"
                  maxLength={500}
                  required
                  className="w-full rounded-xl border border-white/10 bg-[#080b12] px-4 py-3 text-sm text-slate-100 outline-none transition placeholder:text-slate-600 focus:border-cyan-400/50"
                />
              </div>

              <div>
                <label
                  htmlFor="documentId"
                  className="mb-2 block text-xs font-medium text-slate-400"
                >
                  Document ID
                  <span className="ml-2 text-slate-600">
                    Optional
                  </span>
                </label>

                <input
                  id="documentId"
                  type="text"
                  value={documentId}
                  onChange={(event) => setDocumentId(event.target.value)}
                  placeholder="Automatically generated if empty"
                  maxLength={200}
                  className="w-full rounded-xl border border-white/10 bg-[#080b12] px-4 py-3 text-sm text-slate-100 outline-none transition placeholder:text-slate-600 focus:border-cyan-400/50"
                />
              </div>

              <div>
                <label
                  htmlFor="documentText"
                  className="mb-2 block text-xs font-medium text-slate-400"
                >
                  Document content
                </label>

                <textarea
                  id="documentText"
                  value={documentText}
                  onChange={(event) => setDocumentText(event.target.value)}
                  placeholder="Paste your technical documentation, source code, architecture notes or engineering knowledge here..."
                  rows={9}
                  maxLength={500000}
                  required
                  className="w-full resize-y rounded-xl border border-white/10 bg-[#080b12] px-4 py-3 text-sm leading-6 text-slate-100 outline-none transition placeholder:text-slate-600 focus:border-cyan-400/50"
                />

                <p className="mt-2 text-right text-[10px] text-slate-600">
                  {documentText.length.toLocaleString()} / 500,000 characters
                </p>
              </div>

              <button
                type="submit"
                disabled={
                  isIndexing ||
                  !source.trim() ||
                  !documentText.trim()
                }
                className="glow-interactive flex w-full items-center justify-center gap-2 rounded-xl bg-cyan-400 px-4 py-3 text-sm font-semibold text-slate-950 transition hover:bg-cyan-300 disabled:cursor-not-allowed disabled:opacity-40"
              >
                {isIndexing ? "Indexing document..." : "Index document"}
                <span>→</span>
              </button>
            </form>
          </div>

          {/* SEMANTIC SEARCH */}
          <div className="rounded-2xl border border-white/10 bg-[#0b0f18] p-6">

            <div className="mb-6 flex items-center gap-3">
              <div className="flex h-11 w-11 items-center justify-center rounded-xl border border-violet-400/20 bg-violet-400/10 text-xl text-violet-300">
                ⌕
              </div>

              <div>
                <h3 className="font-semibold text-slate-100">
                  Semantic search
                </h3>

                <p className="mt-1 text-xs text-slate-500">
                  Retrieve relevant engineering knowledge
                </p>
              </div>
            </div>

            <form onSubmit={handleSearch} className="space-y-4">

              <div>
                <label
                  htmlFor="searchQuery"
                  className="mb-2 block text-xs font-medium text-slate-400"
                >
                  Search query
                </label>

                <textarea
                  id="searchQuery"
                  value={searchQuery}
                  onChange={(event) => setSearchQuery(event.target.value)}
                  placeholder="e.g. How does LangGraph coordinate multiple AI agents?"
                  rows={4}
                  maxLength={12000}
                  required
                  className="w-full resize-y rounded-xl border border-white/10 bg-[#080b12] px-4 py-3 text-sm leading-6 text-slate-100 outline-none transition placeholder:text-slate-600 focus:border-violet-400/50"
                />
              </div>

              <button
                type="submit"
                disabled={isSearching || !searchQuery.trim()}
                className="glow-interactive flex w-full items-center justify-center gap-2 rounded-xl border border-violet-400/30 bg-violet-400/10 px-4 py-3 text-sm font-semibold text-violet-300 transition hover:bg-violet-400/20 disabled:cursor-not-allowed disabled:opacity-40"
              >
                {isSearching ? "Searching knowledge..." : "Search knowledge"}
                <span>⌕</span>
              </button>
            </form>

            {/* SEARCH RESULTS */}
            {hasSearched && (
              <div className="mt-7 border-t border-white/10 pt-5">

                <div className="mb-4 flex items-center justify-between">
                  <h4 className="text-sm font-semibold text-slate-200">
                    Search results
                  </h4>

                  <span className="rounded-full border border-violet-400/20 bg-violet-400/10 px-3 py-1 text-[10px] text-violet-300">
                    {searchResults.length} found
                  </span>
                </div>

                {searchResults.length === 0 ? (
                  <p className="rounded-xl border border-white/5 bg-white/[0.02] p-4 text-sm text-slate-500">
                    No matching knowledge chunks were returned.
                  </p>
                ) : (
                  <div className="max-h-[500px] space-y-3 overflow-y-auto pr-1">
                    {searchResults.map((result) => (
                      <article
                        key={result.id}
                        className="rounded-xl border border-white/10 bg-[#080b12] p-4"
                      >
                        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                          <span className="max-w-[70%] truncate text-xs font-semibold text-cyan-300">
                            {String(result.metadata.source ?? "Unknown source")}
                          </span>

                          <span className="text-[10px] text-slate-500">
                            Distance: {result.distance.toFixed(4)}
                          </span>
                        </div>

                        <p className="whitespace-pre-wrap break-words text-xs leading-6 text-slate-400">
                          {result.content}
                        </p>

                        <p className="mt-3 break-all text-[10px] text-slate-600">
                          Document: {String(result.metadata.document_id ?? result.id)}
                        </p>
                      </article>
                    ))}
                  </div>
                )}
              </div>
            )}

            {!hasSearched && (
              <div className="mt-6 rounded-xl border border-dashed border-white/10 p-5 text-center">
                <p className="text-sm text-slate-500">
                  Your retrieved knowledge chunks will appear here.
                </p>
              </div>
            )}
          </div>
        </section>

        {/* SESSION DOCUMENTS */}
        <section className="mt-8 rounded-2xl border border-white/10 bg-[#0b0f18] p-6">

          <div className="mb-6 flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="font-semibold text-slate-100">
                Session documents
              </h3>

              <p className="mt-1 text-xs text-slate-500">
                Documents indexed during this dashboard session
              </p>
            </div>

            <span className="rounded-full border border-cyan-400/20 bg-cyan-400/10 px-3 py-1 text-xs text-cyan-300">
              {indexedDocuments.length} tracked
            </span>
          </div>

          {indexedDocuments.length === 0 ? (
            <div className="rounded-xl border border-dashed border-white/10 p-8 text-center">
              <div className="mb-3 text-3xl text-slate-600">
                ◈
              </div>

              <p className="text-sm text-slate-400">
                No documents indexed during this session.
              </p>

              <p className="mt-2 text-xs text-slate-600">
                Successfully indexed documents will appear here.
              </p>
            </div>
          ) : (
            <div className="space-y-3">
              {indexedDocuments.map((document) => (
                <div
                  key={document.document_id}
                  className="flex flex-col justify-between gap-4 rounded-xl border border-white/10 bg-[#080b12] p-4 sm:flex-row sm:items-center"
                >
                  <div className="min-w-0">
                    <p className="truncate text-sm font-medium text-slate-200">
                      {document.source}
                    </p>

                    <p className="mt-1 break-all text-[10px] text-slate-500">
                      ID: {document.document_id}
                    </p>

                    <p className="mt-2 text-xs text-cyan-400">
                      {document.chunks_created} chunks created
                    </p>
                  </div>

                  <button
                    type="button"
                    onClick={() => setDeleteDocumentId(document.document_id)}
                    className="shrink-0 rounded-lg border border-red-400/20 bg-red-400/[0.05] px-4 py-2 text-xs text-red-300 transition hover:border-red-400/50 hover:bg-red-400/10"
                  >
                    Select for deletion
                  </button>
                </div>
              ))}
            </div>
          )}

          {/* DELETE DOCUMENT */}
          <form
            onSubmit={handleDelete}
            className="mt-6 border-t border-white/10 pt-6"
          >
            <label
              htmlFor="deleteDocumentId"
              className="mb-2 block text-xs font-medium text-slate-400"
            >
              Delete document by ID
            </label>

            <div className="flex flex-col gap-3 sm:flex-row">
              <input
                id="deleteDocumentId"
                type="text"
                value={deleteDocumentId}
                onChange={(event) =>
                  setDeleteDocumentId(event.target.value)
                }
                placeholder="Enter the exact document ID"
                maxLength={200}
                className="min-w-0 flex-1 rounded-xl border border-white/10 bg-[#080b12] px-4 py-3 text-sm text-slate-100 outline-none transition placeholder:text-slate-600 focus:border-red-400/40"
              />

              <button
                type="submit"
                disabled={isDeleting || !deleteDocumentId.trim()}
                className="rounded-xl border border-red-400/30 bg-red-400/10 px-5 py-3 text-sm font-medium text-red-300 transition hover:bg-red-400/20 disabled:cursor-not-allowed disabled:opacity-40"
              >
                {isDeleting ? "Deleting..." : "Delete document"}
              </button>
            </div>

            <p className="mt-2 text-[10px] leading-5 text-slate-600">
              Deletion permanently removes the selected document's indexed
              chunks from the ChromaDB collection.
            </p>
          </form>
        </section>

        {/* STORAGE INFORMATION */}
        <section className="mt-8 rounded-2xl border border-white/10 bg-[#0b0f18] p-6">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-cyan-400/10 text-lg text-cyan-300">
              ◉
            </div>

            <div>
              <h3 className="text-sm font-semibold text-slate-200">
                Vector database storage
              </h3>

              <p className="mt-1 text-xs text-slate-500">
                Persistent ChromaDB storage location
              </p>
            </div>
          </div>

          <p className="mt-4 break-all rounded-lg border border-white/5 bg-[#080b12] p-3 font-mono text-xs text-cyan-300/80">
            {isLoadingStats
              ? "Loading storage information..."
              : stats?.storage_directory ?? "Storage information unavailable"}
          </p>

          <button
            type="button"
            onClick={() => {
              setError("");
              setSuccess("");
              void loadStats();
            }}
            disabled={isLoadingStats}
            className="glow-interactive mt-4 rounded-lg border border-white/10 px-4 py-2 text-xs text-slate-400 transition hover:border-cyan-400/40 hover:text-cyan-300 disabled:opacity-40"
          >
            {isLoadingStats ? "Refreshing..." : "↻ Refresh statistics"}
          </button>
        </section>

        {/* FOOTER */}
        <footer className="mt-10 border-t border-white/10 py-6 text-center">
          <p className="text-xs text-slate-600">
            DevForge AI · RAG Knowledge Intelligence · ChromaDB · Gemini
          </p>
        </footer>
      </div>
    </main>
  );
}
