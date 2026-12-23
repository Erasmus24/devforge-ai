"use client";

import { FormEvent, useCallback, useEffect, useState } from "react";
import Link from "next/link";

const API_URL =
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

const PAGE_SIZE = 20;

type ConversationSummary = {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
  message_count: number;
};

type ConversationListResponse = {
  conversations: ConversationSummary[];
  total: number;
  limit: number;
  offset: number;
};

export default function ConversationHistoryPage() {
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [searchInput, setSearchInput] = useState("");
  const [search, setSearch] = useState("");
  const [offset, setOffset] = useState(0);
  const [total, setTotal] = useState(0);

  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState("");
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [deleteError, setDeleteError] = useState("");

  const loadConversations = useCallback(async () => {
    setIsLoading(true);
    setError("");

    try {
      const params = new URLSearchParams({
        search,
        limit: String(PAGE_SIZE),
        offset: String(offset),
      });

      const response = await fetch(
        `${API_URL}/api/conversations?${params.toString()}`
      );

      const data = await response.json().catch(() => ({}));

      if (!response.ok) {
        throw new Error(
          typeof data.detail === "string"
            ? data.detail
            : "Unable to retrieve conversation history."
        );
      }

      const result = data as ConversationListResponse;

      if (!Array.isArray(result.conversations)) {
        throw new Error("The conversation history returned an invalid response.");
      }

      setConversations(result.conversations);
      setTotal(result.total);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "An unexpected error occurred."
      );
    } finally {
      setIsLoading(false);
    }
  }, [search, offset]);

  useEffect(() => {
    void loadConversations();
  }, [loadConversations]);

  function handleSearch(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setOffset(0);
    setSearch(searchInput.trim());
  }

  async function handleDelete(conversationId: string) {
    setDeletingId(conversationId);
    setDeleteError("");

    try {
      const response = await fetch(
        `${API_URL}/api/conversations/${encodeURIComponent(conversationId)}`,
        { method: "DELETE" }
      );

      const data = await response.json().catch(() => ({}));

      if (!response.ok) {
        throw new Error(
          typeof data.detail === "string"
            ? data.detail
            : "Unable to delete this conversation."
        );
      }

      if (conversations.length === 1 && offset > 0) {
        setOffset((previous) => Math.max(0, previous - PAGE_SIZE));
      } else {
        await loadConversations();
      }
    } catch (err) {
      setDeleteError(
        err instanceof Error
          ? err.message
          : "An unexpected error occurred while deleting."
      );
    } finally {
      setDeletingId(null);
    }
  }

  const currentPage = Math.floor(offset / PAGE_SIZE) + 1;
  const totalPages = Math.max(1, Math.ceil(total / PAGE_SIZE));
  const rangeStart = total === 0 ? 0 : offset + 1;
  const rangeEnd = Math.min(offset + PAGE_SIZE, total);

  return (
    <main className="min-h-screen bg-[#080b12] text-slate-100">
      <header className="sticky top-0 z-20 border-b border-slate-800 bg-[#0b111b]/95 backdrop-blur">
        <div className="mx-auto flex max-w-[1400px] flex-wrap items-center justify-between gap-4 px-5 py-4 lg:px-8">
          <div className="flex flex-wrap items-center gap-3">
            <Link
              href="/"
              className="rounded-lg border border-cyan-800 bg-cyan-950/30 px-3 py-2 text-xs font-bold text-cyan-300 transition hover:border-cyan-500"
            >
              &larr; Back to Home
            </Link>

            <Link
              href="/ai-studio"
              className="rounded-lg border border-slate-700 px-3 py-2 text-xs font-semibold text-slate-300 transition hover:border-cyan-700 hover:text-cyan-300"
            >
              AI Studio
            </Link>

            <Link
              href="/ai-studio/prompts"
              className="rounded-lg border border-slate-700 px-3 py-2 text-xs font-semibold text-slate-300 transition hover:border-cyan-700 hover:text-cyan-300"
            >
              Prompt Manager
            </Link>

            <Link
              href="/ai-studio/models"
              className="rounded-lg border border-slate-700 px-3 py-2 text-xs font-semibold text-slate-300 transition hover:border-cyan-700 hover:text-cyan-300"
            >
              Model Catalogue
            </Link>
          </div>

          <span className="rounded-full border border-emerald-800/60 bg-emerald-950/30 px-3 py-1.5 text-xs font-medium text-emerald-300">
            Persistent storage
          </span>
        </div>
      </header>

      <div className="mx-auto max-w-[1400px] px-5 py-10 lg:px-8">
        <section className="mb-8">
          <p className="mb-2 text-xs font-bold uppercase tracking-[0.25em] text-cyan-500">
            Generative AI Platform
          </p>

          <div className="flex flex-wrap items-end justify-between gap-4">
            <div>
              <h1 className="text-3xl font-bold tracking-tight text-white">
                Conversation History
              </h1>
              <p className="mt-2 max-w-2xl text-sm leading-6 text-slate-400">
                Browse, search and manage your saved AI Playground
                conversations. Reopen a conversation to review its original
                prompt, response and generation settings.
              </p>
            </div>

            <Link
              href="/ai-studio"
              className="rounded-lg border border-cyan-700 bg-cyan-950/40 px-4 py-2.5 text-xs font-bold text-cyan-300 transition hover:border-cyan-500 hover:bg-cyan-950/70"
            >
              + New Playground session
            </Link>
          </div>
        </section>

        <section className="mb-6 grid grid-cols-1 gap-4 sm:grid-cols-2">
          <div className="rounded-xl border border-slate-800 bg-[#0b111b] p-5">
            <p className="text-xs font-medium text-slate-500">
              Saved conversations
            </p>
            <p className="mt-2 text-3xl font-bold tabular-nums text-white">
              {total}
            </p>
          </div>

          <div className="rounded-xl border border-slate-800 bg-[#0b111b] p-5">
            <p className="text-xs font-medium text-slate-500">
              Current page
            </p>
            <p className="mt-2 text-3xl font-bold tabular-nums text-white">
              {currentPage}
              <span className="ml-2 text-base font-medium text-slate-500">
                / {totalPages}
              </span>
            </p>
          </div>
        </section>

        <section className="rounded-2xl border border-slate-800 bg-[#0b111b] p-5 sm:p-6">
          <form
            onSubmit={handleSearch}
            className="mb-6 flex flex-col gap-3 sm:flex-row"
          >
            <input
              type="search"
              value={searchInput}
              onChange={(event) => setSearchInput(event.target.value)}
              placeholder="Search conversation titles and message content..."
              maxLength={200}
              className="min-w-0 flex-1 rounded-lg border border-slate-700 bg-[#080d16] px-4 py-3 text-sm text-slate-200 outline-none transition placeholder:text-slate-600 focus:border-cyan-600"
            />

            <button
              type="submit"
              disabled={isLoading}
              className="rounded-lg border border-cyan-700 bg-cyan-950/50 px-6 py-3 text-xs font-bold text-cyan-300 transition hover:border-cyan-500 disabled:cursor-not-allowed disabled:opacity-50"
            >
              Search
            </button>

            <button
              type="button"
              onClick={() => {
                setSearchInput("");
                setSearch("");
                setOffset(0);
              }}
              disabled={!search && !searchInput}
              className="rounded-lg border border-slate-700 px-5 py-3 text-xs font-semibold text-slate-400 transition hover:border-slate-500 hover:text-white disabled:cursor-not-allowed disabled:opacity-40"
            >
              Reset
            </button>
          </form>

          {error && (
            <div className="mb-5 rounded-lg border border-red-900/70 bg-red-950/30 p-4">
              <p className="text-sm text-red-300">{error}</p>
              <button
                type="button"
                onClick={() => void loadConversations()}
                className="mt-3 text-xs font-bold text-red-200 underline underline-offset-4"
              >
                Try again
              </button>
            </div>
          )}

          {deleteError && (
            <div className="mb-5 rounded-lg border border-red-900/70 bg-red-950/30 p-3 text-sm text-red-300">
              {deleteError}
            </div>
          )}

          <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-sm font-semibold text-white">
              Saved sessions
            </h2>
            <span className="text-xs text-slate-500">
              Showing {rangeStart}–{rangeEnd} of {total}
            </span>
          </div>

          {isLoading ? (
            <div className="rounded-xl border border-slate-800 bg-[#080d16] px-5 py-16 text-center">
              <div className="mx-auto mb-3 h-7 w-7 animate-spin rounded-full border-2 border-slate-700 border-t-cyan-400" />
              <p className="text-sm text-slate-400">
                Loading saved conversations...
              </p>
            </div>
          ) : conversations.length === 0 ? (
            <div className="rounded-xl border border-dashed border-slate-800 bg-[#080d16] px-5 py-16 text-center">
              <div className="mb-3 text-3xl text-slate-600">◷</div>
              <h3 className="text-sm font-semibold text-slate-300">
                {search
                  ? "No matching conversations"
                  : "No saved conversations yet"}
              </h3>
              <p className="mx-auto mt-2 max-w-md text-xs leading-5 text-slate-500">
                {search
                  ? "Try a different search term or reset the search."
                  : "Generate a response in the AI Playground. Successful generations will appear here automatically."}
              </p>
              {!search && (
                <Link
                  href="/ai-studio"
                  className="mt-5 inline-flex rounded-lg border border-cyan-700 bg-cyan-950/40 px-4 py-2.5 text-xs font-bold text-cyan-300 transition hover:border-cyan-500"
                >
                  Open AI Playground
                </Link>
              )}
            </div>
          ) : (
            <div className="space-y-3">
              {conversations.map((conversation) => (
                <article
                  key={conversation.id}
                  className="rounded-xl border border-slate-800 bg-[#080d16] p-4 transition hover:border-slate-700 sm:p-5"
                >
                  <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
                    <div className="min-w-0 flex-1">
                      <h3 className="break-words text-sm font-semibold leading-6 text-slate-200">
                        {conversation.title || "Untitled conversation"}
                      </h3>

                      <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-2 text-[11px] text-slate-500">
                        <span>
                          Updated:{" "}
                          {new Date(conversation.updated_at).toLocaleString()}
                        </span>
                        <span>
                          {conversation.message_count} messages
                        </span>
                      </div>

                      <p className="mt-2 break-all font-mono text-[10px] text-slate-600">
                        ID: {conversation.id}
                      </p>
                    </div>

                    <div className="flex shrink-0 flex-wrap items-center gap-2">
                      <Link
                        href={`/ai-studio?conversationId=${encodeURIComponent(conversation.id)}`}
                        className="rounded-lg border border-cyan-700 bg-cyan-950/40 px-4 py-2.5 text-xs font-bold text-cyan-300 transition hover:border-cyan-500 hover:bg-cyan-950/70"
                      >
                        Reopen in Playground
                      </Link>

                      <button
                        type="button"
                        onClick={() => void handleDelete(conversation.id)}
                        disabled={deletingId !== null}
                        className="rounded-lg border border-red-900/70 px-4 py-2.5 text-xs font-semibold text-red-300 transition hover:border-red-600 hover:bg-red-950/30 disabled:cursor-not-allowed disabled:opacity-40"
                      >
                        {deletingId === conversation.id
                          ? "Deleting..."
                          : "Delete"}
                      </button>
                    </div>
                  </div>
                </article>
              ))}
            </div>
          )}

          {!isLoading && total > PAGE_SIZE && (
            <div className="mt-6 flex flex-wrap items-center justify-between gap-3 border-t border-slate-800 pt-5">
              <button
                type="button"
                onClick={() =>
                  setOffset((previous) => Math.max(0, previous - PAGE_SIZE))
                }
                disabled={offset === 0}
                className="rounded-lg border border-slate-700 px-4 py-2.5 text-xs font-semibold text-slate-300 transition hover:border-cyan-700 hover:text-cyan-300 disabled:cursor-not-allowed disabled:opacity-40"
              >
                &larr; Previous
              </button>

              <span className="text-xs text-slate-500">
                Page {currentPage} of {totalPages}
              </span>

              <button
                type="button"
                onClick={() => setOffset((previous) => previous + PAGE_SIZE)}
                disabled={offset + PAGE_SIZE >= total}
                className="rounded-lg border border-slate-700 px-4 py-2.5 text-xs font-semibold text-slate-300 transition hover:border-cyan-700 hover:text-cyan-300 disabled:cursor-not-allowed disabled:opacity-40"
              >
                Next &rarr;
              </button>
            </div>
          )}
        </section>

        <footer className="mt-10 border-t border-slate-800 py-5 text-center text-xs text-slate-600">
          DevForge AI Studio · Persistent Playground conversation storage
        </footer>
      </div>
    </main>
  );
}