"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import Link from "next/link";

const API_URL =
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

type Model = {
  id: string;
  name: string;
  provider: string;
  role: string;
  configuration_source: string;
  configured: boolean;
  selectable: boolean;
  capabilities: string[];
  context_window: number | null;
  supports_vision: boolean | null;
  supports_tools: boolean | null;
};

type CatalogueResponse = {
  provider: string;
  models: Model[];
  total: number;
  selection_enabled: boolean;
};

const roleLabels: Record<string, string> = {
  primary: "Primary model",
  fallback: "Fallback model",
  secondary_fallback: "Secondary fallback",
};

function roleStyle(role: string) {
  if (role === "primary") {
    return "border-cyan-700/70 bg-cyan-950/50 text-cyan-300";
  }

  if (role === "fallback") {
    return "border-violet-700/70 bg-violet-950/40 text-violet-300";
  }

  return "border-amber-700/70 bg-amber-950/30 text-amber-300";
}

function MetadataItem({
  label,
  value,
}: {
  label: string;
  value: string;
}) {
  return (
    <div className="flex items-center justify-between gap-4 border-b border-slate-800/80 py-3 last:border-0">
      <span className="text-xs text-slate-500">{label}</span>
      <span className="text-right text-xs font-medium text-slate-300">
        {value}
      </span>
    </div>
  );
}

export default function ModelCataloguePage() {
  const [catalogue, setCatalogue] =
    useState<CatalogueResponse | null>(null);

  const [search, setSearch] = useState("");
  const [roleFilter, setRoleFilter] = useState("all");
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState("");

  const loadCatalogue = useCallback(async () => {
    setIsLoading(true);
    setError("");

    try {
      const response = await fetch(`${API_URL}/api/models`);
      const data = await response.json().catch(() => ({}));

      if (!response.ok) {
        throw new Error(
          typeof data.detail === "string"
            ? data.detail
            : "Unable to retrieve the model catalogue."
        );
      }

      setCatalogue(data as CatalogueResponse);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "An unexpected error occurred."
      );
    } finally {
      setIsLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadCatalogue();
  }, [loadCatalogue]);

  const filteredModels = useMemo(() => {
    if (!catalogue) return [];

    const normalizedSearch = search.trim().toLowerCase();

    return catalogue.models.filter((model) => {
      const matchesSearch =
        !normalizedSearch ||
        model.name.toLowerCase().includes(normalizedSearch) ||
        model.id.toLowerCase().includes(normalizedSearch) ||
        model.provider.toLowerCase().includes(normalizedSearch);

      const matchesRole =
        roleFilter === "all" || model.role === roleFilter;

      return matchesSearch && matchesRole;
    });
  }, [catalogue, search, roleFilter]);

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
              href="/ai-studio/prompts"
              className="rounded-lg border border-slate-700 px-3 py-2 text-xs font-semibold text-slate-300 transition hover:border-cyan-700 hover:text-cyan-300"
            >
              Prompt Manager
            </Link>
          </div>

          <span className="rounded-full border border-emerald-800/60 bg-emerald-950/30 px-3 py-1.5 text-xs font-medium text-emerald-300">
            Model catalogue
          </span>
        </div>
      </header>

      <div className="mx-auto max-w-[1600px] px-5 py-8 lg:px-8">
        <section className="mb-8">
          <p className="mb-2 text-xs font-bold uppercase tracking-[0.25em] text-cyan-500">
            Generative AI Platform
          </p>

          <h1 className="text-3xl font-bold tracking-tight text-white">
            Model Catalogue
          </h1>

          <p className="mt-2 max-w-3xl text-sm leading-6 text-slate-400">
            Explore the models configured in DevForge AI, inspect their
            provider and fallback roles, and review the capabilities
            currently exposed by the platform.
          </p>
        </section>

        {error && (
          <div className="mb-6 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-rose-800/70 bg-rose-950/30 p-4">
            <p className="text-sm text-rose-300">{error}</p>

            <button
              onClick={() => void loadCatalogue()}
              className="rounded-lg border border-rose-700 px-3 py-2 text-xs font-semibold text-rose-200 transition hover:bg-rose-950"
            >
              Retry
            </button>
          </div>
        )}

        {isLoading ? (
          <div className="flex min-h-64 flex-col items-center justify-center gap-3 rounded-2xl border border-slate-800 bg-[#0b111b]">
            <span className="h-8 w-8 animate-spin rounded-full border-2 border-cyan-900 border-t-cyan-400" />
            <p className="text-sm text-slate-400">
              Loading configured models...
            </p>
          </div>
        ) : catalogue ? (
          <>
            <section className="mb-8 grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
              <div className="rounded-xl border border-slate-800 bg-[#0b111b] p-5">
                <p className="text-xs font-medium text-slate-500">
                  Configured models
                </p>
                <p className="mt-3 text-3xl font-bold text-white">
                  {catalogue.total}
                </p>
                <p className="mt-2 text-xs text-slate-500">
                  Registered in the active model configuration
                </p>
              </div>

              <div className="rounded-xl border border-slate-800 bg-[#0b111b] p-5">
                <p className="text-xs font-medium text-slate-500">
                  Provider
                </p>
                <p className="mt-3 text-xl font-bold text-cyan-300">
                  {catalogue.provider}
                </p>
                <p className="mt-2 text-xs text-slate-500">
                  Current provider integration
                </p>
              </div>

              <div className="rounded-xl border border-slate-800 bg-[#0b111b] p-5">
                <p className="text-xs font-medium text-slate-500">
                  Model selection
                </p>
                <p className="mt-3 text-xl font-bold text-amber-300">
                  {catalogue.selection_enabled ? "Enabled" : "Not enabled"}
                </p>
                <p className="mt-2 text-xs text-slate-500">
                  Models currently use automatic fallback configuration
                </p>
              </div>
            </section>

            <section className="mb-6 flex flex-col gap-4 rounded-xl border border-slate-800 bg-[#0b111b] p-4 md:flex-row md:items-center">
              <div className="flex-1">
                <label
                  htmlFor="model-search"
                  className="mb-2 block text-xs font-semibold text-slate-400"
                >
                  Search models
                </label>

                <input
                  id="model-search"
                  type="search"
                  value={search}
                  onChange={(event) => setSearch(event.target.value)}
                  placeholder="Search by model name or provider..."
                  className="w-full rounded-lg border border-slate-700 bg-[#080d16] px-4 py-3 text-sm text-slate-200 outline-none transition placeholder:text-slate-600 focus:border-cyan-600"
                />
              </div>

              <div className="w-full md:w-64">
                <label
                  htmlFor="role-filter"
                  className="mb-2 block text-xs font-semibold text-slate-400"
                >
                  Model role
                </label>

                <select
                  id="role-filter"
                  value={roleFilter}
                  onChange={(event) => setRoleFilter(event.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-[#080d16] px-4 py-3 text-sm text-slate-200 outline-none focus:border-cyan-600"
                >
                  <option value="all">All roles</option>
                  <option value="primary">Primary</option>
                  <option value="fallback">Fallback</option>
                  <option value="secondary_fallback">
                    Secondary fallback
                  </option>
                </select>
              </div>

              <button
                onClick={() => void loadCatalogue()}
                className="self-end rounded-lg border border-cyan-800 px-4 py-3 text-xs font-bold text-cyan-300 transition hover:border-cyan-500 hover:bg-cyan-950/40"
              >
                Refresh
              </button>
            </section>

            <section>
              <div className="mb-4 flex items-center justify-between gap-3">
                <h2 className="text-lg font-bold text-white">
                  Available configuration
                </h2>

                <span className="text-xs text-slate-500">
                  {filteredModels.length} of {catalogue.total} models
                </span>
              </div>

              {filteredModels.length === 0 ? (
                <div className="rounded-xl border border-dashed border-slate-800 px-5 py-14 text-center">
                  <p className="text-sm font-semibold text-slate-300">
                    No matching models
                  </p>
                  <p className="mt-2 text-xs text-slate-500">
                    Try another search term or role filter.
                  </p>
                </div>
              ) : (
                <div className="grid gap-5 lg:grid-cols-2 xl:grid-cols-3">
                  {filteredModels.map((model) => (
                    <article
                      key={model.id}
                      className="rounded-xl border border-slate-800 bg-[#0b111b] p-5 transition hover:border-cyan-900/80"
                    >
                      <div className="mb-5 flex items-start justify-between gap-3">
                        <div className="flex h-11 w-11 items-center justify-center rounded-xl border border-cyan-800/60 bg-cyan-950/40 text-xl text-cyan-300">
                          ✧
                        </div>

                        <span
                          className={`rounded-full border px-3 py-1.5 text-[10px] font-bold ${roleStyle(model.role)}`}
                        >
                          {roleLabels[model.role] || model.role}
                        </span>
                      </div>

                      <h3 className="break-all text-base font-bold text-white">
                        {model.name}
                      </h3>

                      <p className="mt-1 text-xs text-slate-500">
                        {model.provider}
                      </p>

                      <div className="mt-5 border-t border-slate-800">
                        <MetadataItem
                          label="Model ID"
                          value={model.id}
                        />

                        <MetadataItem
                          label="Configuration"
                          value={
                            model.configuration_source === "environment"
                              ? "Environment variable"
                              : "Default setting"
                          }
                        />

                        <MetadataItem
                          label="Configured"
                          value={model.configured ? "Yes" : "No"}
                        />

                        <MetadataItem
                          label="Playground selection"
                          value={
                            model.selectable ? "Selectable" : "Not enabled"
                          }
                        />

                        <MetadataItem
                          label="Context window"
                          value={
                            model.context_window !== null
                              ? model.context_window.toLocaleString()
                              : "Not documented"
                          }
                        />

                        <MetadataItem
                          label="Vision support"
                          value={
                            model.supports_vision === null
                              ? "Not documented"
                              : model.supports_vision
                                ? "Supported"
                                : "Not supported"
                          }
                        />

                        <MetadataItem
                          label="Tool support"
                          value={
                            model.supports_tools === null
                              ? "Not documented"
                              : model.supports_tools
                                ? "Supported"
                                : "Not supported"
                          }
                        />
                      </div>

                      <div className="mt-5">
                        <p className="mb-2 text-[10px] font-bold uppercase tracking-wider text-slate-500">
                          Exposed capabilities
                        </p>

                        <div className="flex flex-wrap gap-2">
                          {model.capabilities.map((capability) => (
                            <span
                              key={capability}
                              className="rounded-md border border-cyan-900/60 bg-cyan-950/30 px-2.5 py-1.5 text-[10px] font-medium text-cyan-300"
                            >
                              {capability.replaceAll("_", " ")}
                            </span>
                          ))}
                        </div>
                      </div>
                    </article>
                  ))}
                </div>
              )}
            </section>

            <div className="mt-8 rounded-xl border border-amber-900/50 bg-amber-950/20 p-4">
              <p className="text-xs font-semibold text-amber-300">
                Configuration information
              </p>

              <p className="mt-2 text-xs leading-5 text-slate-400">
                A configured model is registered in the backend settings.
                This catalogue does not independently verify provider
                availability or model specifications. The Playground
                currently uses automatic primary and fallback selection.
              </p>
            </div>
          </>
        ) : null}

        <footer className="mt-10 border-t border-slate-800 py-5 text-center text-xs text-slate-600">
          DevForge AI Studio · Model Catalogue
        </footer>
      </div>
    </main>
  );
}
