"use client";

import { FormEvent, useCallback, useEffect, useMemo, useState } from "react";
import Link from "next/link";

const API_URL =
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

type PromptVariable = {
  name: string;
  description: string;
  default_value: string | null;
  required: boolean;
};

type Prompt = {
  id: string;
  name: string;
  description: string;
  category: string;
  system_instruction: string | null;
  template: string;
  variables: PromptVariable[];
  created_at: string;
  updated_at: string;
};

type PromptListResponse = {
  prompts: Prompt[];
  total: number;
  limit: number;
  offset: number;
};

const emptyForm = {
  name: "",
  description: "",
  category: "general",
  system_instruction: "",
  template: "",
};

function extractVariables(template: string): string[] {
  const matches = template.matchAll(
    /\{\{\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\}\}/g
  );

  return [...new Set(Array.from(matches, (match) => match[1]))];
}

export default function PromptLibraryPage() {
  const [prompts, setPrompts] = useState<Prompt[]>([]);
  const [total, setTotal] = useState(0);
  const [search, setSearch] = useState("");
  const [categoryFilter, setCategoryFilter] = useState("all");

  const [form, setForm] = useState(emptyForm);
  const [variables, setVariables] = useState<PromptVariable[]>([]);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [showEditor, setShowEditor] = useState(false);

  const [isLoading, setIsLoading] = useState(true);
  const [isSaving, setIsSaving] = useState(false);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [error, setError] = useState("");
  const [success, setSuccess] = useState("");

  const categories = useMemo(
    () => [...new Set(prompts.map((prompt) => prompt.category))].sort(),
    [prompts]
  );

  const loadPrompts = useCallback(async () => {
    setIsLoading(true);
    setError("");

    try {
      const params = new URLSearchParams({
        search: search.trim(),
        limit: "100",
        offset: "0",
      });

      if (categoryFilter !== "all") {
        params.set("category", categoryFilter);
      }

      const response = await fetch(
        `${API_URL}/api/prompts?${params.toString()}`
      );

      const data = await response.json().catch(() => ({}));

      if (!response.ok) {
        throw new Error(
          typeof data.detail === "string"
            ? data.detail
            : "Could not retrieve saved prompts."
        );
      }

      const result = data as PromptListResponse;
      setPrompts(result.prompts);
      setTotal(result.total);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "An unexpected error occurred while loading prompts."
      );
    } finally {
      setIsLoading(false);
    }
  }, [search, categoryFilter]);

  useEffect(() => {
    const timer = window.setTimeout(() => {
      void loadPrompts();
    }, 250);

    return () => window.clearTimeout(timer);
  }, [loadPrompts]);

  function openCreateEditor() {
    setForm(emptyForm);
    setVariables([]);
    setEditingId(null);
    setError("");
    setSuccess("");
    setShowEditor(true);
  }

  function openEditEditor(prompt: Prompt) {
    setForm({
      name: prompt.name,
      description: prompt.description,
      category: prompt.category,
      system_instruction: prompt.system_instruction || "",
      template: prompt.template,
    });

    setVariables(prompt.variables.map((variable) => ({ ...variable })));
    setEditingId(prompt.id);
    setError("");
    setSuccess("");
    setShowEditor(true);
  }

  function updateTemplate(template: string) {
    const names = extractVariables(template);

    setForm((previous) => ({ ...previous, template }));

    setVariables((previous) =>
      names.map((name) => {
        const existing = previous.find((variable) => variable.name === name);

        return existing || {
          name,
          description: "",
          default_value: "",
          required: true,
        };
      })
    );
  }

  function updateVariable(
    name: string,
    field: keyof PromptVariable,
    value: string | boolean
  ) {
    setVariables((previous) =>
      previous.map((variable) =>
        variable.name === name
          ? { ...variable, [field]: value }
          : variable
      )
    );
  }

  async function handleSave(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();

    if (isSaving) return;

    setIsSaving(true);
    setError("");
    setSuccess("");

    try {
      const payload = {
        ...form,
        name: form.name.trim(),
        description: form.description.trim(),
        category: form.category.trim().toLowerCase(),
        system_instruction: form.system_instruction.trim() || null,
        template: form.template.trim(),
        variables: variables.map((variable) => ({
          ...variable,
          default_value: variable.default_value || null,
        })),
      };

      const response = await fetch(
        editingId
          ? `${API_URL}/api/prompts/${editingId}`
          : `${API_URL}/api/prompts`,
        {
          method: editingId ? "PUT" : "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        }
      );

      const data = await response.json().catch(() => ({}));

      if (!response.ok) {
        throw new Error(
          typeof data.detail === "string"
            ? data.detail
            : "The prompt could not be saved."
        );
      }

      setShowEditor(false);
      setSuccess(editingId ? "Prompt updated successfully." : "Prompt saved successfully.");
      await loadPrompts();
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "An unexpected error occurred."
      );
    } finally {
      setIsSaving(false);
    }
  }

  async function handleDelete(prompt: Prompt) {
    const confirmed = window.confirm(
      `Delete "${prompt.name}"? This action cannot be undone.`
    );

    if (!confirmed) return;

    setDeletingId(prompt.id);
    setError("");
    setSuccess("");

    try {
      const response = await fetch(
        `${API_URL}/api/prompts/${prompt.id}`,
        { method: "DELETE" }
      );

      const data = await response.json().catch(() => ({}));

      if (!response.ok) {
        throw new Error(
          typeof data.detail === "string"
            ? data.detail
            : "The prompt could not be deleted."
        );
      }

      setSuccess("Prompt deleted successfully.");
      await loadPrompts();
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "An unexpected error occurred."
      );
    } finally {
      setDeletingId(null);
    }
  }

  return (
    <main className="min-h-screen bg-[#080b12] text-slate-100">
      <header className="sticky top-0 z-20 border-b border-slate-800 bg-[#0b111b]/95 backdrop-blur">
        <div className="mx-auto flex max-w-[1600px] flex-wrap items-center justify-between gap-4 px-5 py-4 lg:px-8">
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
              href="/ai-studio/models"
              className="rounded-lg border border-slate-700 px-3 py-2 text-xs font-semibold text-slate-300 transition hover:border-cyan-700 hover:text-cyan-300"
            >
              Model Catalogue
            </Link>
            <div>
              <h1 className="text-lg font-bold tracking-wide text-white">
                <span className="mr-2 text-cyan-400">✧</span>
                Prompt Management
              </h1>
              <p className="text-xs text-slate-500">
                Build and manage reusable AI prompts
              </p>
            </div>
          </div>

          <span className="rounded-full border border-emerald-800/60 bg-emerald-950/30 px-3 py-1.5 text-xs font-medium text-emerald-300">
            Persistent prompt library
          </span>
        </div>
      </header>

      <div className="mx-auto max-w-[1600px] px-5 py-8 lg:px-8">
        <section className="mb-8 flex flex-wrap items-end justify-between gap-5">
          <div>
            <p className="mb-2 text-xs font-bold uppercase tracking-[0.25em] text-cyan-500">
              Generative AI Platform
            </p>
            <h2 className="text-3xl font-bold tracking-tight text-white">
              Prompt Library
            </h2>
            <p className="mt-2 max-w-2xl text-sm leading-6 text-slate-400">
              Create, organize and reuse prompt templates across your AI
              experimentation workflows.
            </p>
          </div>

          <button
            type="button"
            onClick={openCreateEditor}
            className="rounded-lg border border-cyan-400/40 bg-cyan-500 px-5 py-3 text-sm font-bold text-slate-950 transition hover:bg-cyan-300"
          >
            + Create prompt
          </button>
        </section>

        {error && (
          <div
            role="alert"
            className="mb-5 rounded-lg border border-red-900/70 bg-red-950/30 px-4 py-3 text-sm text-red-300"
          >
            {error}
          </div>
        )}

        {success && (
          <div
            role="status"
            className="mb-5 rounded-lg border border-emerald-900/70 bg-emerald-950/30 px-4 py-3 text-sm text-emerald-300"
          >
            {success}
          </div>
        )}

        {showEditor && (
          <section className="mb-8 rounded-2xl border border-cyan-900/70 bg-[#0b111b] p-5 shadow-xl shadow-black/20 sm:p-7">
            <div className="mb-6 flex flex-wrap items-center justify-between gap-3">
              <div>
                <p className="text-xs font-bold uppercase tracking-widest text-cyan-500">
                  Prompt editor
                </p>
                <h3 className="mt-1 text-xl font-bold text-white">
                  {editingId ? "Edit prompt" : "Create a prompt"}
                </h3>
              </div>
              <button
                type="button"
                onClick={() => setShowEditor(false)}
                className="rounded-lg border border-slate-700 px-3 py-2 text-xs text-slate-300 hover:border-slate-500"
              >
                Close editor
              </button>
            </div>

            <form onSubmit={handleSave} className="space-y-5">
              <div className="grid grid-cols-1 gap-5 md:grid-cols-2">
                <div>
                  <label htmlFor="prompt-name" className="mb-2 block text-sm font-medium text-slate-300">
                    Prompt name
                  </label>
                  <input
                    id="prompt-name"
                    value={form.name}
                    onChange={(event) => setForm({ ...form, name: event.target.value })}
                    maxLength={150}
                    required
                    placeholder="e.g. Technical documentation assistant"
                    className="w-full rounded-lg border border-slate-700 bg-[#080d16] px-3 py-3 text-sm text-white outline-none focus:border-cyan-600"
                  />
                </div>

                <div>
                  <label htmlFor="prompt-category" className="mb-2 block text-sm font-medium text-slate-300">
                    Category
                  </label>
                  <input
                    id="prompt-category"
                    value={form.category}
                    onChange={(event) => setForm({ ...form, category: event.target.value })}
                    maxLength={50}
                    required
                    placeholder="general, coding, research..."
                    className="w-full rounded-lg border border-slate-700 bg-[#080d16] px-3 py-3 text-sm text-white outline-none focus:border-cyan-600"
                  />
                </div>
              </div>

              <div>
                <label htmlFor="prompt-description" className="mb-2 block text-sm font-medium text-slate-300">
                  Description
                </label>
                <textarea
                  id="prompt-description"
                  value={form.description}
                  onChange={(event) => setForm({ ...form, description: event.target.value })}
                  rows={2}
                  maxLength={1000}
                  placeholder="Describe what this prompt is designed to do..."
                  className="w-full resize-y rounded-lg border border-slate-700 bg-[#080d16] p-3 text-sm text-white outline-none focus:border-cyan-600"
                />
              </div>

              <div>
                <label htmlFor="prompt-system" className="mb-2 block text-sm font-medium text-slate-300">
                  System instructions <span className="text-xs font-normal text-slate-500">Optional</span>
                </label>
                <textarea
                  id="prompt-system"
                  value={form.system_instruction}
                  onChange={(event) => setForm({ ...form, system_instruction: event.target.value })}
                  rows={3}
                  maxLength={4000}
                  placeholder="Define the AI's role, behaviour and response style..."
                  className="w-full resize-y rounded-lg border border-slate-700 bg-[#080d16] p-3 text-sm text-white outline-none focus:border-cyan-600"
                />
              </div>

              <div>
                <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                  <label htmlFor="prompt-template" className="text-sm font-medium text-slate-300">
                    Prompt template
                  </label>
                  <span className="text-xs text-slate-500">
                    Use {"{{variable_name}}"} to define variables
                  </span>
                </div>
                <textarea
                  id="prompt-template"
                  value={form.template}
                  onChange={(event) => updateTemplate(event.target.value)}
                  rows={7}
                  maxLength={12000}
                  required
                  placeholder={"Explain {{topic}} for a {{audience}} audience."}
                  className="w-full resize-y rounded-lg border border-slate-700 bg-[#080d16] p-4 font-mono text-sm leading-7 text-slate-200 outline-none focus:border-cyan-600"
                />
                <p className="mt-1 text-right text-xs text-slate-500">
                  {form.template.length.toLocaleString()} / 12,000 characters
                </p>
              </div>

              <div className="rounded-xl border border-slate-800 bg-[#080d16] p-4">
                <div className="mb-4 flex items-center justify-between gap-3">
                  <div>
                    <h4 className="text-sm font-semibold text-white">Template variables</h4>
                    <p className="mt-1 text-xs text-slate-500">
                      Variables are detected automatically from your template.
                    </p>
                  </div>
                  <span className="rounded-md bg-cyan-950/50 px-2 py-1 text-xs text-cyan-300">
                    {variables.length} detected
                  </span>
                </div>

                {variables.length === 0 ? (
                  <p className="rounded-lg border border-dashed border-slate-700 p-5 text-center text-xs text-slate-500">
                    Add a placeholder such as {"{{topic}}"} to your template to configure a variable.
                  </p>
                ) : (
                  <div className="space-y-4">
                    {variables.map((variable) => (
                      <div key={variable.name} className="rounded-lg border border-slate-800 p-3">
                        <div className="mb-3 flex items-center justify-between">
                          <span className="font-mono text-sm font-semibold text-cyan-300">
                            {"{{" + variable.name + "}}"}
                          </span>
                          <label className="flex items-center gap-2 text-xs text-slate-400">
                            <input
                              type="checkbox"
                              checked={variable.required}
                              onChange={(event) => updateVariable(variable.name, "required", event.target.checked)}
                              className="accent-cyan-400"
                            />
                            Required
                          </label>
                        </div>
                        <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                          <input
                            value={variable.description}
                            onChange={(event) => updateVariable(variable.name, "description", event.target.value)}
                            maxLength={500}
                            placeholder="Variable description"
                            className="w-full rounded-lg border border-slate-700 bg-[#0b111b] px-3 py-2.5 text-xs text-white outline-none focus:border-cyan-600"
                          />
                          <input
                            value={variable.default_value || ""}
                            onChange={(event) => updateVariable(variable.name, "default_value", event.target.value)}
                            maxLength={4000}
                            placeholder="Default value (optional)"
                            className="w-full rounded-lg border border-slate-700 bg-[#0b111b] px-3 py-2.5 text-xs text-white outline-none focus:border-cyan-600"
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              <div className="flex flex-wrap justify-end gap-3 border-t border-slate-800 pt-5">
                <button
                  type="button"
                  onClick={() => setShowEditor(false)}
                  className="rounded-lg border border-slate-700 px-4 py-2.5 text-sm text-slate-300 hover:border-slate-500"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={isSaving || !form.name.trim() || !form.template.trim()}
                  className="rounded-lg border border-cyan-400/40 bg-cyan-500 px-5 py-2.5 text-sm font-bold text-slate-950 transition hover:bg-cyan-300 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  {isSaving ? "Saving..." : editingId ? "Save changes" : "Save prompt"}
                </button>
              </div>
            </form>
          </section>
        )}

        <section className="rounded-2xl border border-slate-800 bg-[#0b111b] p-5 sm:p-6">
          <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="text-base font-semibold text-white">Saved prompts</h3>
              <p className="mt-1 text-xs text-slate-500">
                {total} prompt{total === 1 ? "" : "s"} in your library
              </p>
            </div>
            <div className="flex flex-wrap gap-2">
              <input
                value={search}
                onChange={(event) => setSearch(event.target.value)}
                placeholder="Search prompts..."
                aria-label="Search prompts"
                className="w-full rounded-lg border border-slate-700 bg-[#080d16] px-3 py-2.5 text-sm text-white outline-none focus:border-cyan-600 sm:w-64"
              />
              <select
                value={categoryFilter}
                onChange={(event) => setCategoryFilter(event.target.value)}
                aria-label="Filter by category"
                className="rounded-lg border border-slate-700 bg-[#080d16] px-3 py-2.5 text-sm text-slate-300 outline-none focus:border-cyan-600"
              >
                <option value="all">All categories</option>
                {categories.map((category) => (
                  <option key={category} value={category}>{category}</option>
                ))}
              </select>
            </div>
          </div>

          {isLoading ? (
            <div className="flex min-h-48 flex-col items-center justify-center gap-3">
              <span className="h-7 w-7 animate-spin rounded-full border-2 border-cyan-900 border-t-cyan-400" />
              <p className="text-sm text-slate-400">Loading prompt library...</p>
            </div>
          ) : prompts.length === 0 ? (
            <div className="rounded-xl border border-dashed border-slate-800 px-5 py-14 text-center">
              <span className="text-3xl text-cyan-500/70">⌘</span>
              <h4 className="mt-3 text-sm font-semibold text-slate-200">
                {search || categoryFilter !== "all" ? "No matching prompts" : "Your prompt library is empty"}
              </h4>
              <p className="mx-auto mt-2 max-w-md text-xs leading-5 text-slate-500">
                {search || categoryFilter !== "all"
                  ? "Try changing your search or category filter."
                  : "Create your first reusable prompt template to start building your library."}
              </p>
              {!search && categoryFilter === "all" && (
                <button
                  type="button"
                  onClick={openCreateEditor}
                  className="mt-5 rounded-lg border border-cyan-400/40 bg-cyan-500 px-4 py-2.5 text-xs font-bold text-slate-950 hover:bg-cyan-300"
                >
                  Create your first prompt
                </button>
              )}
            </div>
          ) : (
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
              {prompts.map((prompt) => (
                <article
                  key={prompt.id}
                  className="flex flex-col rounded-xl border border-slate-800 bg-[#080d16] p-5 transition hover:border-slate-600"
                >
                  <div className="flex items-start justify-between gap-3">
                    <div className="min-w-0">
                      <h4 className="break-words text-sm font-semibold text-white">
                        {prompt.name}
                      </h4>
                      <p className="mt-1 text-xs leading-5 text-slate-500">
                        {prompt.description || "No description provided."}
                      </p>
                    </div>
                    <span className="shrink-0 rounded-md border border-cyan-900 bg-cyan-950/30 px-2 py-1 text-[10px] font-semibold uppercase tracking-wide text-cyan-300">
                      {prompt.category}
                    </span>
                  </div>

                  <div className="my-4 rounded-lg border border-slate-800 bg-[#0b111b] p-3">
                    <p className="line-clamp-3 whitespace-pre-wrap font-mono text-xs leading-5 text-slate-400">
                      {prompt.template}
                    </p>
                  </div>

                  <div className="mb-4 flex flex-wrap gap-2">
                    {prompt.variables.map((variable) => (
                      <span
                        key={variable.name}
                        className="rounded-md bg-slate-800 px-2 py-1 font-mono text-[10px] text-slate-300"
                      >
                        {`{{${variable.name}}}`}
                      </span>
                    ))}
                    {prompt.variables.length === 0 && (
                      <span className="text-[10px] text-slate-600">No variables</span>
                    )}
                  </div>

                  <div className="mt-auto flex flex-wrap items-center justify-between gap-3 border-t border-slate-800 pt-4">
                    <span className="text-[10px] text-slate-600">
                      Updated {new Date(prompt.updated_at).toLocaleDateString()}
                    </span>
                    <div className="flex flex-wrap gap-2">
                      <button
                        type="button"
                        onClick={() => openEditEditor(prompt)}
                        className="rounded-md border border-slate-700 px-3 py-1.5 text-xs text-slate-300 hover:border-cyan-700 hover:text-cyan-300"
                      >
                        Edit
                      </button>
                      <button
                        type="button"
                        onClick={() => void handleDelete(prompt)}
                        disabled={deletingId === prompt.id}
                        className="rounded-md border border-red-900/70 px-3 py-1.5 text-xs text-red-300 hover:bg-red-950/30 disabled:opacity-50"
                      >
                        {deletingId === prompt.id ? "Deleting..." : "Delete"}
                      </button>
                      <Link
                        href={`/ai-studio?promptId=${encodeURIComponent(prompt.id)}`}
                        className="rounded-md border border-cyan-800 bg-cyan-950/30 px-3 py-1.5 text-xs font-semibold text-cyan-300 hover:border-cyan-500"
                      >
                        Use in Playground
                      </Link>
                    </div>
                  </div>
                </article>
              ))}
            </div>
          )}
        </section>

        <footer className="mt-10 border-t border-slate-800 py-5 text-center text-xs text-slate-600">
          DevForge AI Studio · Prompt Management
        </footer>
      </div>
    </main>
  );
}
