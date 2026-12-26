"use client";

import { FormEvent, useEffect, useState } from "react";
import Link from "next/link";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

const API_URL =
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

type PlaygroundResponse = {
  answer: string;
  model_id: string;
  provider: string;
  strategy: string;
  conversation_id: string | null;
};

type CatalogueModel = {
  id: string;
  name: string;
  role: string;
  selectable: boolean;
};

type ModelCatalogueResponse = {
  models: CatalogueModel[];
  selection_enabled: boolean;
};

type PlaygroundEntry = {
  id: number;
  conversationId: string | null;
  prompt: string;
  answer: string;
  provider: string;
  modelId: string;
  strategy: string;
  temperature: number;
  maxOutputTokens: number;
  createdAt: string;
};

type SavedPrompt = {
  id: string;
  name: string;
  system_instruction: string | null;
  template: string;
};

type SavedConversationMessage = {
  id: string;
  conversation_id: string;
  role: string;
  content: string;
  model_id: string | null;
  provider: string | null;
  strategy: string | null;
  system_instruction: string | null;
  temperature: number | null;
  max_output_tokens: number | null;
  created_at: string;
};

type SavedConversation = {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
  messages: SavedConversationMessage[];
};

export default function AIStudioPage() {
  const [prompt, setPrompt] = useState("");
  const [systemInstruction, setSystemInstruction] = useState("");
  const [temperature, setTemperature] = useState(0.2);
  const [maxOutputTokens, setMaxOutputTokens] = useState(2048);

  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState("");
  const [history, setHistory] = useState<PlaygroundEntry[]>([]);
  const [activeResult, setActiveResult] =
    useState<PlaygroundEntry | null>(null);
  const [loadedPromptName, setLoadedPromptName] = useState("");

  const [models, setModels] = useState<CatalogueModel[]>([]);
  const [selectedModelId, setSelectedModelId] = useState("");
  const [modelsLoading, setModelsLoading] = useState(true);
  const [modelsError, setModelsError] = useState("");

  useEffect(() => {
    const searchParams = new URLSearchParams(window.location.search);

    if (searchParams.get("conversationId")) return;

    const promptId = searchParams.get("promptId");

    if (!promptId) return;

    const savedPromptId = promptId;
    let cancelled = false;

    async function loadSavedPrompt() {
      try {
        const response = await fetch(
          `${API_URL}/api/prompts/${encodeURIComponent(savedPromptId)}`
        );

        const data = await response.json().catch(() => ({}));

        if (!response.ok) {
          throw new Error(
            typeof data.detail === "string"
              ? data.detail
              : "The saved prompt could not be loaded."
          );
        }

        const savedPrompt = data as SavedPrompt;

        if (cancelled) return;

        setPrompt(savedPrompt.template);
        setSystemInstruction(savedPrompt.system_instruction || "");
        setLoadedPromptName(savedPrompt.name);
        setError("");
      } catch (err) {
        if (cancelled) return;

        setError(
          err instanceof Error
            ? err.message
            : "An unexpected error occurred while loading the saved prompt."
        );
      }
    }

    loadSavedPrompt();

    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    const conversationId = new URLSearchParams(window.location.search).get(
      "conversationId"
    );

    if (!conversationId) return;

    const savedConversationId = conversationId;
    let cancelled = false;

    async function loadConversation() {
      try {
        setIsLoading(true);
        setError("");

        const response = await fetch(
          `${API_URL}/api/conversations/${encodeURIComponent(savedConversationId)}`
        );

        const data = await response.json().catch(() => ({}));

        if (!response.ok) {
          throw new Error(
            typeof data.detail === "string"
              ? data.detail
              : "The saved conversation could not be loaded."
          );
        }

        const conversation = data as SavedConversation;

        const userMessage = [...conversation.messages]
          .reverse()
          .find((message) => message.role === "user");

        const assistantMessage = [...conversation.messages]
          .reverse()
          .find((message) => message.role === "assistant");

        if (!userMessage || !assistantMessage) {
          throw new Error(
            "The saved conversation does not contain a complete exchange."
          );
        }

        if (cancelled) return;

        const restoredTemperature =
          typeof assistantMessage.temperature === "number"
            ? assistantMessage.temperature
            : 0.2;

        const restoredMaxOutputTokens =
          typeof assistantMessage.max_output_tokens === "number"
            ? assistantMessage.max_output_tokens
            : 2048;

        const entry: PlaygroundEntry = {
          id: Date.now(),
          conversationId: conversation.id,
          prompt: userMessage.content,
          answer: assistantMessage.content,
          provider: assistantMessage.provider || "Gemini",
          modelId: assistantMessage.model_id || "Unknown model",
          strategy: assistantMessage.strategy || "automatic_fallback",
          temperature: restoredTemperature,
          maxOutputTokens: restoredMaxOutputTokens,
          createdAt: new Date(
            assistantMessage.created_at || conversation.updated_at
          ).toLocaleString(),
        };

        setPrompt(userMessage.content);
        setSystemInstruction(assistantMessage.system_instruction || "");
        setTemperature(restoredTemperature);
        setMaxOutputTokens(restoredMaxOutputTokens);

        setSelectedModelId(
          assistantMessage.strategy === "selected"
            ? assistantMessage.model_id || ""
            : ""
        );

        setActiveResult(entry);
        setHistory((previous) => [
          entry,
          ...previous.filter(
            (item) => item.conversationId !== conversation.id
          ),
        ]);
        setLoadedPromptName("");
      } catch (err) {
        if (cancelled) return;

        setError(
          err instanceof Error
            ? err.message
            : "An unexpected error occurred while restoring the conversation."
        );
      } finally {
        if (!cancelled) {
          setIsLoading(false);
        }
      }
    }

    void loadConversation();

    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    let cancelled = false;

    async function loadModels() {
      try {
        const response = await fetch(`${API_URL}/api/models`);
        const data = await response.json().catch(() => ({}));

        if (!response.ok) {
          throw new Error(
            typeof data.detail === "string"
              ? data.detail
              : "The model catalogue could not be loaded."
          );
        }

        const catalogue = data as ModelCatalogueResponse;

        if (!Array.isArray(catalogue.models)) {
          throw new Error("The model catalogue returned an invalid response.");
        }

        if (cancelled) return;

        setModels(catalogue.models.filter((model) => model.selectable));
        setModelsError("");
      } catch (err) {
        if (cancelled) return;

        setModelsError(
          err instanceof Error
            ? err.message
            : "The model catalogue could not be loaded."
        );
      } finally {
        if (!cancelled) {
          setModelsLoading(false);
        }
      }
    }

    loadModels();

    return () => {
      cancelled = true;
    };
  }, []);

  async function handleGenerate(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();

    if (isLoading || !prompt.trim()) return;

    setIsLoading(true);
    setError("");
    setActiveResult(null);

    try {
      const response = await fetch(`${API_URL}/api/ai/playground`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          prompt: prompt.trim(),
          system_instruction: systemInstruction.trim() || null,
          temperature,
          max_output_tokens: maxOutputTokens,
          model_id: selectedModelId || null,
        }),
      });

      const data = await response.json().catch(() => ({}));

      if (!response.ok) {
        throw new Error(
          typeof data.detail === "string"
            ? data.detail
            : "The AI request could not be completed."
        );
      }

      const result = data as PlaygroundResponse;

      if (typeof result.answer !== "string" || !result.answer.trim()) {
        throw new Error("The AI provider returned an empty response.");
      }

      if (typeof result.model_id !== "string" || !result.model_id.trim()) {
        throw new Error("The AI service did not identify the model used.");
      }

      const entry: PlaygroundEntry = {
        id: Date.now(),
        conversationId: result.conversation_id || null,
        prompt: prompt.trim(),
        answer: result.answer,
        provider: result.provider || "Gemini",
        modelId: result.model_id,
        strategy: result.strategy || "automatic_fallback",
        temperature,
        maxOutputTokens,
        createdAt: new Date().toLocaleString(),
      };

      setActiveResult(entry);
      setHistory((previous) => [entry, ...previous]);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "An unexpected error occurred while generating the response."
      );
    } finally {
      setIsLoading(false);
    }
  }

  function clearHistory() {
    setHistory([]);
    setActiveResult(null);
  }

  return (
    <main className="min-h-screen bg-[#080b12] text-slate-100">
      <header className="sticky top-0 z-20 border-b border-slate-800 bg-[#0b111b]/95 backdrop-blur">
        <div className="mx-auto flex max-w-[1600px] flex-wrap items-center justify-between gap-4 px-5 py-4 lg:px-8">
          <div className="flex items-center gap-4">
            <Link
              href="/"
              className="inline-flex items-center rounded-lg border border-cyan-800 bg-cyan-950/30 px-3 py-2 text-xs font-bold text-cyan-300 transition hover:border-cyan-500 hover:bg-cyan-950/60"
            >
              &larr; Back to Home
            </Link>

            <div>
              <div className="flex items-center gap-2">
                <span className="text-xl font-bold text-cyan-400">✦</span>
                <h1 className="text-lg font-bold tracking-wide text-white">
                  DevForge AI Studio
                </h1>
              </div>
              <p className="text-xs text-slate-500">
                Generative AI experimentation workspace
              </p>
            </div>
          </div>

          <div className="flex items-center gap-3">
            <Link
              href="/ai-studio/prompts"
              className="inline-flex items-center gap-2 rounded-lg border border-cyan-800 bg-cyan-950/30 px-4 py-2 text-xs font-bold text-cyan-300 transition hover:border-cyan-500 hover:bg-cyan-950/60"
            >
              <span>✎</span>
              Prompt Manager
            </Link>

            <Link
              href="/ai-studio/history"
              className="inline-flex items-center gap-2 rounded-lg border border-cyan-800 bg-cyan-950/30 px-4 py-2 text-xs font-bold text-cyan-300 transition hover:border-cyan-500 hover:bg-cyan-950/60"
            >
              Conversation History
            </Link>

            <Link
              href="/ai-studio/analytics"
              className="inline-flex items-center gap-2 rounded-lg border border-cyan-800 bg-cyan-950/30 px-4 py-2 text-xs font-bold text-cyan-300 transition hover:border-cyan-500 hover:bg-cyan-950/60"
            >
              Usage Analytics
            </Link>

            <Link
              href="/ai-studio/evaluations"
              className="inline-flex items-center gap-2 rounded-lg border border-cyan-800 bg-cyan-950/30 px-4 py-2 text-xs font-bold text-cyan-300 transition hover:border-cyan-500 hover:bg-cyan-950/60"
            >
              Evaluation Lab
            </Link>

            <Link
              href="/ai-studio/models"
              className="inline-flex items-center gap-2 rounded-lg border border-slate-700 px-4 py-2 text-xs font-bold text-slate-300 transition hover:border-cyan-600 hover:text-cyan-300"
            >
              <span>◈</span>
              Model Catalogue
            </Link>
            <div className="flex items-center gap-2 rounded-full border border-emerald-800/60 bg-emerald-950/30 px-3 py-1.5">
            <span className="h-2 w-2 rounded-full bg-emerald-400" />
            <span className="text-xs font-medium text-emerald-300">
              Playground available
            </span>
            </div>
          </div>
        </div>
      </header>

      <div className="mx-auto max-w-[1600px] px-5 py-8 lg:px-8">
        <section className="mb-8">
          <p className="mb-2 text-xs font-bold uppercase tracking-[0.25em] text-cyan-500">
            Generative AI Platform
          </p>
          <h2 className="text-3xl font-bold tracking-tight text-white">
            Model Playground
          </h2>
          <p className="mt-2 max-w-3xl text-sm leading-6 text-slate-400">
            Experiment with prompts, configure generation parameters and
            inspect model responses in a dedicated workspace.
          </p>

          {loadedPromptName && (
            <p className="mt-3 inline-flex items-center gap-2 rounded-lg border border-cyan-800/60 bg-cyan-950/30 px-3 py-2 text-xs text-cyan-300">
              Loaded saved prompt: {loadedPromptName}
            </p>
          )}
        </section>

        <div className="grid grid-cols-1 gap-6 xl:grid-cols-[minmax(0,1.5fr)_minmax(320px,0.8fr)]">
          <section className="space-y-6">
            <form
              onSubmit={handleGenerate}
              className="rounded-2xl border border-slate-800 bg-[#0b111b] p-5 shadow-xl shadow-black/20 sm:p-7"
            >
              <div className="mb-6 flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h3 className="text-base font-semibold text-white">
                    Prompt configuration
                  </h3>
                  <p className="mt-1 text-xs text-slate-500">
                    Configure your input and generation settings.
                  </p>
                </div>
                <span className="rounded-md border border-cyan-900 bg-cyan-950/30 px-2.5 py-1 text-xs font-medium text-cyan-300">
                  Gemini
                </span>
              </div>

              <div className="mb-6">
                <label
                  htmlFor="playground-model"
                  className="mb-2 block text-sm font-medium text-slate-300"
                >
                  AI model
                </label>
                <select
                  id="playground-model"
                  value={selectedModelId}
                  onChange={(event) => setSelectedModelId(event.target.value)}
                  disabled={modelsLoading || models.length === 0}
                  className="w-full rounded-xl border border-slate-700 bg-[#080d16] px-4 py-3 text-sm text-slate-200 outline-none transition focus:border-cyan-600 focus:ring-1 focus:ring-cyan-600 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  <option value="">Automatic (recommended)</option>
                  {models.map((model) => (
                    <option key={model.id} value={model.id}>
                      {model.name} · {model.role} ({model.id})
                    </option>
                  ))}
                </select>
                <p className="mt-2 text-xs text-slate-500">
                  {modelsLoading
                    ? "Loading available models..."
                    : modelsError
                      ? modelsError
                      : selectedModelId
                        ? "Explicit selection: only this model will be used. Automatic fallback is disabled."
                        : "Automatically tries configured models in fallback order."}
                </p>
              </div>

              <label
                htmlFor="system-instruction"
                className="mb-2 block text-sm font-medium text-slate-300"
              >
                System instructions
                <span className="ml-2 text-xs font-normal text-slate-500">
                  Optional
                </span>
              </label>
              <textarea
                id="system-instruction"
                value={systemInstruction}
                onChange={(event) => setSystemInstruction(event.target.value)}
                placeholder="Define how the AI should behave, its role and response style..."
                rows={3}
                maxLength={4000}
                className="mb-6 w-full resize-y rounded-xl border border-slate-700 bg-[#080d16] p-4 text-sm text-slate-200 outline-none transition placeholder:text-slate-600 focus:border-cyan-600 focus:ring-1 focus:ring-cyan-600"
              />

              <label
                htmlFor="prompt"
                className="mb-2 block text-sm font-medium text-slate-300"
              >
                Prompt
              </label>
              <textarea
                id="prompt"
                value={prompt}
                onChange={(event) => setPrompt(event.target.value)}
                placeholder="Enter your prompt here..."
                rows={9}
                maxLength={12000}
                required
                className="w-full resize-y rounded-xl border border-slate-700 bg-[#080d16] p-4 text-sm leading-7 text-slate-200 outline-none transition placeholder:text-slate-600 focus:border-cyan-600 focus:ring-1 focus:ring-cyan-600"
              />
              <div className="mt-2 flex justify-end text-xs text-slate-500">
                {prompt.length.toLocaleString()} / 12,000 characters
              </div>

              <div className="my-7 border-t border-slate-800" />

              <h3 className="mb-5 text-sm font-semibold text-white">
                Generation parameters
              </h3>

              <div className="grid grid-cols-1 gap-6 sm:grid-cols-2">
                <div>
                  <div className="mb-3 flex items-center justify-between">
                    <label
                      htmlFor="temperature"
                      className="text-sm font-medium text-slate-300"
                    >
                      Temperature
                    </label>
                    <span className="rounded-md bg-cyan-950/50 px-2 py-1 text-xs font-semibold tabular-nums text-cyan-300">
                      {temperature.toFixed(1)}
                    </span>
                  </div>
                  <input
                    id="temperature"
                    type="range"
                    min="0"
                    max="2"
                    step="0.1"
                    value={temperature}
                    onChange={(event) =>
                      setTemperature(Number(event.target.value))
                    }
                    className="w-full accent-cyan-400"
                  />
                  <div className="mt-2 flex justify-between text-xs text-slate-500">
                    <span>Precise</span>
                    <span>Creative</span>
                  </div>
                </div>

                <div>
                  <label
                    htmlFor="max-tokens"
                    className="mb-3 block text-sm font-medium text-slate-300"
                  >
                    Maximum output tokens
                  </label>
                  <input
                    id="max-tokens"
                    type="number"
                    min="1"
                    max="8192"
                    step="1"
                    value={maxOutputTokens}
                    onChange={(event) =>
                      setMaxOutputTokens(
                        Math.min(
                          8192,
                          Math.max(1, Number(event.target.value) || 1)
                        )
                      )
                    }
                    className="w-full rounded-lg border border-slate-700 bg-[#080d16] px-3 py-2.5 text-sm text-slate-200 outline-none focus:border-cyan-600"
                  />
                  <p className="mt-2 text-xs text-slate-500">
                    Range: 1–8192 tokens
                  </p>
                </div>
              </div>

              {error && (
                <div
                  role="alert"
                  className="mt-6 rounded-lg border border-red-900/70 bg-red-950/30 px-4 py-3 text-sm text-red-300"
                >
                  {error}
                </div>
              )}

              <div className="mt-7 flex flex-wrap items-center justify-between gap-3">
                <p className="text-xs text-slate-500">
                  Requests use your configured Gemini API connection.
                </p>
                <button
                  type="submit"
                  disabled={isLoading || !prompt.trim()}
                  className="inline-flex min-w-40 items-center justify-center gap-2 rounded-lg border border-cyan-400/40 bg-cyan-500 px-5 py-3 text-sm font-bold text-slate-950 transition hover:bg-cyan-300 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  {isLoading ? (
                    <>
                      <span className="h-4 w-4 animate-spin rounded-full border-2 border-slate-900/30 border-t-slate-950" />
                      Generating...
                    </>
                  ) : (
                    <>
                      <span>✦</span>
                      Generate response
                    </>
                  )}
                </button>
              </div>
            </form>

            <section className="overflow-hidden rounded-2xl border border-slate-800 bg-[#0b111b]">
              <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 px-5 py-4">
                <div>
                  <h3 className="text-sm font-semibold text-white">
                    Model response
                  </h3>
                  <p className="mt-1 text-xs text-slate-500">
                    Generated output appears here.
                  </p>
                </div>
                {activeResult && (
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-md border border-emerald-900 bg-emerald-950/30 px-2.5 py-1 text-xs text-emerald-300">
                      {activeResult.provider}
                    </span>
                    <span className="rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs text-slate-300">
                      {activeResult.modelId}
                    </span>
                    <span className="rounded-md border border-cyan-900 bg-cyan-950/30 px-2.5 py-1 text-xs text-cyan-300">
                      {activeResult.strategy === "selected"
                        ? "Explicit selection"
                        : "Automatic mode"}
                    </span>
                  </div>
                )}
              </div>

              <div className="min-h-64 p-5 sm:p-7">
                {isLoading ? (
                  <div className="flex min-h-52 flex-col items-center justify-center gap-3 text-center">
                    <span className="h-8 w-8 animate-spin rounded-full border-2 border-cyan-900 border-t-cyan-400" />
                    <p className="text-sm text-cyan-300">
                      Generating your response...
                    </p>
                    <p className="text-xs text-slate-500">
                      The model is processing your prompt.
                    </p>
                  </div>
                ) : activeResult ? (
                  <div className="markdown-content">
                    <ReactMarkdown remarkPlugins={[remarkGfm]}>
                      {activeResult.answer}
                    </ReactMarkdown>
                  </div>
                ) : (
                  <div className="flex min-h-52 flex-col items-center justify-center text-center">
                    <span className="mb-4 text-3xl text-cyan-500/70">✧</span>
                    <p className="text-sm font-medium text-slate-300">
                      Your response will appear here
                    </p>
                    <p className="mt-2 max-w-sm text-xs leading-5 text-slate-500">
                      Enter a prompt, adjust your generation settings and
                      select Generate response to start experimenting.
                    </p>
                  </div>
                )}
              </div>
            </section>
          </section>

          <aside className="space-y-6">
            <section className="rounded-2xl border border-slate-800 bg-[#0b111b] p-5">
              <h3 className="text-sm font-semibold text-white">
                Playground overview
              </h3>
              <p className="mt-2 text-xs leading-5 text-slate-500">
                Experiment with configured Gemini models. Use automatic
                fallback or explicitly select a model for your generation.
              </p>

              <div className="mt-5 space-y-3">
                <div className="flex items-center justify-between rounded-lg border border-slate-800 bg-[#080d16] p-3">
                  <span className="text-xs text-slate-400">Provider</span>
                  <span className="text-xs font-semibold text-cyan-300">
                    Gemini
                  </span>
                </div>
                <div className="flex items-center justify-between rounded-lg border border-slate-800 bg-[#080d16] p-3">
                  <span className="text-xs text-slate-400">Temperature</span>
                  <span className="text-xs font-semibold text-slate-200">
                    {temperature.toFixed(1)}
                  </span>
                </div>
                <div className="flex items-center justify-between rounded-lg border border-slate-800 bg-[#080d16] p-3">
                  <span className="text-xs text-slate-400">Output limit</span>
                  <span className="text-xs font-semibold text-slate-200">
                    {maxOutputTokens}
                  </span>
                </div>
              </div>
            </section>

            <section className="rounded-2xl border border-slate-800 bg-[#0b111b] p-5">
              <div className="mb-4 flex items-center justify-between gap-3">
                <div>
                  <h3 className="text-sm font-semibold text-white">
                    Session history
                  </h3>
                  <p className="mt-1 text-xs text-slate-500">
                    {history.length} generated response
                    {history.length === 1 ? "" : "s"} in this session
                  </p>
                </div>
                <button
                  type="button"
                  onClick={clearHistory}
                  disabled={history.length === 0}
                  className="rounded-md border border-slate-700 px-2.5 py-1.5 text-xs text-slate-400 transition hover:border-red-800 hover:text-red-300 disabled:cursor-not-allowed disabled:opacity-40"
                >
                  Clear
                </button>
              </div>

              {history.length === 0 ? (
                <p className="rounded-lg border border-dashed border-slate-800 px-4 py-8 text-center text-xs text-slate-500">
                  Your generated responses will be listed here.
                </p>
              ) : (
                <div className="max-h-[560px] space-y-3 overflow-y-auto pr-1">
                  {history.map((entry) => (
                    <button
                      key={entry.id}
                      type="button"
                      onClick={() => setActiveResult(entry)}
                      className={`w-full rounded-lg border p-3 text-left transition ${
                        activeResult?.id === entry.id
                          ? "border-cyan-700 bg-cyan-950/30"
                          : "border-slate-800 bg-[#080d16] hover:border-slate-600"
                      }`}
                    >
                      <p className="line-clamp-2 text-xs font-medium leading-5 text-slate-200">
                        {entry.prompt}
                      </p>
                      <div className="mt-2 flex flex-wrap items-center justify-between gap-2">
                        <span className="text-[10px] text-slate-400">
                          {entry.modelId}
                        </span>
                        <span className="text-[10px] text-slate-600">
                          {entry.createdAt}
                        </span>
                      </div>
                      <p className="mt-1 text-[10px] text-cyan-500">
                        {entry.strategy === "selected"
                          ? "Explicit selection"
                          : "Automatic mode"}
                      </p>
                    </button>
                  ))}
                </div>
              )}
            </section>
          </aside>
        </div>

        <footer className="mt-10 border-t border-slate-800 py-5 text-center text-xs text-slate-600">
          DevForge AI Studio · Generative AI experimentation environment
        </footer>
      </div>
    </main>
  );
}
