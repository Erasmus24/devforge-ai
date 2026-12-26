"use client";

import { useCallback, useEffect, useMemo, useState, type FormEvent } from "react";
import Link from "next/link";

const API_URL =
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

type Model = {
  id: string;
  name: string;
  provider: string;
  role: string;
  selectable: boolean;
};

type TestCase = {
  id: string;
  name: string;
  prompt: string;
  required_phrases: string[];
  reference_answer: string | null;
};

type EvaluationResult = {
  id: string;
  run_id: string;
  case_id: string;
  case_name: string;
  model_id: string;
  status: "success" | "failed" | "timeout";
  response: string | null;
  score: number | null;
  passed: boolean | null;
  matched_phrases: string[];
  missing_phrases: string[];
  reference_answer: string | null;
  generation_id: string | null;
  input_tokens: number | null;
  output_tokens: number | null;
  total_tokens: number | null;
  duration_ms: number | null;
  error_category: string | null;
  created_at: string;
};

type EvaluationRun = {
  id: string;
  name: string;
  status: "running" | "completed" | "completed_with_errors" | "failed";
  selected_models: string[];
  test_cases: TestCase[];
  settings: {
    system_instruction?: string | null;
    temperature?: number;
    max_output_tokens?: number;
  };
  total_cases: number;
  total_results: number;
  failed_results: number;
  created_at: string;
  completed_at: string | null;
  results?: EvaluationResult[];
};

type RunListResponse = {
  items: EvaluationRun[];
  limit: number;
  offset: number;
};

type DraftCase = {
  id: string;
  name: string;
  prompt: string;
  requiredPhrases: string;
  referenceAnswer: string;
};

const initialCase = (): DraftCase => ({
  id: "case-initial",
  name: "Test case 1",
  prompt: "",
  requiredPhrases: "",
  referenceAnswer: "",
});

function formatDate(value: string | null) {
  if (!value) return "—";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
}

function formatDuration(value: number | null) {
  if (value === null || value === undefined) return "—";
  return value >= 1000
    ? `${(value / 1000).toFixed(2)} s`
    : `${value.toFixed(0)} ms`;
}

function formatTokens(value: number | null) {
  return value === null || value === undefined
    ? "—"
    : value.toLocaleString();
}

function statusStyle(status: EvaluationRun["status"] | EvaluationResult["status"]) {
  if (status === "completed" || status === "success") {
    return "border-emerald-800/70 bg-emerald-950/30 text-emerald-300";
  }
  if (status === "completed_with_errors" || status === "timeout") {
    return "border-amber-800/70 bg-amber-950/30 text-amber-300";
  }
  if (status === "running") {
    return "border-cyan-800/70 bg-cyan-950/30 text-cyan-300";
  }
  return "border-rose-800/70 bg-rose-950/30 text-rose-300";
}

function StatusLabel({ status }: { status: string }) {
  return (
    <span
      className={`inline-flex rounded-full border px-2.5 py-1 text-[11px] font-semibold ${statusStyle(
        status as EvaluationRun["status"]
      )}`}
    >
      {status.replaceAll("_", " ")}
    </span>
  );
}

function Metric({
  label,
  value,
}: {
  label: string;
  value: string;
}) {
  return (
    <div className="rounded-lg border border-slate-800 bg-[#080d16] p-3">
      <p className="text-[11px] font-medium text-slate-500">{label}</p>
      <p className="mt-1 text-sm font-semibold text-slate-200">{value}</p>
    </div>
  );
}

export default function EvaluationLabPage() {
  const [models, setModels] = useState<Model[]>([]);
  const [selectedModels, setSelectedModels] = useState<string[]>([]);
  const [modelsLoading, setModelsLoading] = useState(true);
  const [modelsError, setModelsError] = useState("");

  const [runName, setRunName] = useState("Model comparison");
  const [cases, setCases] = useState<DraftCase[]>([initialCase()]);
  const [systemInstruction, setSystemInstruction] = useState("");
  const [temperature, setTemperature] = useState(0.2);
  const [maxOutputTokens, setMaxOutputTokens] = useState(2048);

  const [runs, setRuns] = useState<EvaluationRun[]>([]);
  const [selectedRun, setSelectedRun] = useState<EvaluationRun | null>(null);
  const [historyLoading, setHistoryLoading] = useState(true);
  const [detailLoading, setDetailLoading] = useState(false);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");

  const selectableModels = useMemo(
    () => models.filter((model) => model.selectable),
    [models]
  );

  const loadModels = useCallback(async () => {
    setModelsLoading(true);
    setModelsError("");

    try {
      const response = await fetch(`${API_URL}/api/models`);
      const data = await response.json().catch(() => ({}));

      if (!response.ok) {
        throw new Error(
          typeof data.detail === "string"
            ? data.detail
            : "Unable to load the model catalogue."
        );
      }

      const available = Array.isArray(data.models)
        ? (data.models as Model[]).filter((model) => model.selectable)
        : [];

      setModels(available);
      setSelectedModels((current) => {
        const stillAvailable = current.filter((id) =>
          available.some((model) => model.id === id)
        );
        if (stillAvailable.length >= 2) return stillAvailable.slice(0, 3);
        return available.slice(0, 2).map((model) => model.id);
      });
    } catch (err) {
      setModelsError(
        err instanceof Error ? err.message : "Unable to load models."
      );
    } finally {
      setModelsLoading(false);
    }
  }, []);

  const loadRuns = useCallback(async () => {
    setHistoryLoading(true);

    try {
      const response = await fetch(
        `${API_URL}/api/ai-studio/evaluations/runs?limit=30&offset=0`
      );
      const data = await response.json().catch(() => ({}));

      if (!response.ok) {
        throw new Error(
          typeof data.detail === "string"
            ? data.detail
            : "Unable to load evaluation history."
        );
      }

      const payload = data as RunListResponse;
      setRuns(Array.isArray(payload.items) ? payload.items : []);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Unable to load evaluation history."
      );
    } finally {
      setHistoryLoading(false);
    }
  }, []);

  const loadRunDetail = useCallback(async (runId: string) => {
    setDetailLoading(true);
    setError("");

    try {
      const response = await fetch(
        `${API_URL}/api/ai-studio/evaluations/runs/${encodeURIComponent(runId)}`
      );
      const data = await response.json().catch(() => ({}));

      if (!response.ok) {
        throw new Error(
          typeof data.detail === "string"
            ? data.detail
            : "Unable to load this evaluation run."
        );
      }

      setSelectedRun(data as EvaluationRun);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Unable to load evaluation details."
      );
    } finally {
      setDetailLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadModels();
    void loadRuns();
  }, [loadModels, loadRuns]);

  function toggleModel(modelId: string) {
    setSelectedModels((current) => {
      if (current.includes(modelId)) {
        return current.filter((id) => id !== modelId);
      }
      if (current.length >= 3) return current;
      return [...current, modelId];
    });
  }

  function updateCase(index: number, field: keyof DraftCase, value: string) {
    setCases((current) =>
      current.map((item, itemIndex) =>
        itemIndex === index ? { ...item, [field]: value } : item
      )
    );
  }

  function addCase() {
    if (cases.length >= 5) return;
    setCases((current) => [
      ...current,
      {
        id: `case-${crypto.randomUUID()}`,
        name: `Test case ${current.length + 1}`,
        prompt: "",
        requiredPhrases: "",
        referenceAnswer: "",
      },
    ]);
  }

  function removeCase(index: number) {
    if (cases.length <= 1) return;
    setCases((current) => current.filter((_, itemIndex) => itemIndex !== index));
  }

  async function submitRun(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError("");
    setNotice("");

    if (selectedModels.length < 2 || selectedModels.length > 3) {
      setError("Select between two and three models.");
      return;
    }

    if (
      cases.some(
        (item) => !item.name.trim() || !item.prompt.trim()
      )
    ) {
      setError("Every test case needs a name and a prompt.");
      return;
    }

    const payload = {
      name: runName.trim(),
      model_ids: selectedModels,
      test_cases: cases.map((item, index) => ({
        id: item.id,
        name: item.name.trim(),
        prompt: item.prompt.trim(),
        required_phrases: item.requiredPhrases
          .split("\n")
          .map((phrase) => phrase.trim())
          .filter(Boolean),
        reference_answer: item.referenceAnswer.trim() || null,
      })),
      system_instruction: systemInstruction.trim() || null,
      temperature,
      max_output_tokens: maxOutputTokens,
    };

    setIsSubmitting(true);

    try {
      const response = await fetch(
        `${API_URL}/api/ai-studio/evaluations/runs`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        }
      );

      const data = await response.json().catch(() => ({}));

      if (!response.ok) {
        const detail = data.detail;
        throw new Error(
          typeof detail === "string"
            ? detail
            : Array.isArray(detail)
              ? detail.map((item: { msg?: string }) => item.msg || "Invalid input").join("; ")
              : "The evaluation run could not be completed."
        );
      }

      const run = data as EvaluationRun;
      setSelectedRun(run);
      setNotice("Evaluation run completed and saved.");
      await loadRuns();
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "An unexpected error occurred during evaluation."
      );
      await loadRuns();
    } finally {
      setIsSubmitting(false);
    }
  }

  const resultGroups = useMemo(() => {
    if (!selectedRun?.results) return [];
    return selectedRun.test_cases.map((testCase) => ({
      testCase,
      results: selectedRun.results!.filter(
        (result) => result.case_id === testCase.id
      ),
    }));
  }, [selectedRun]);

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
          </div>
          <span className="rounded-full border border-cyan-800/70 bg-cyan-950/30 px-3 py-1.5 text-xs font-medium text-cyan-300">
            Evaluation Lab
          </span>
        </div>
      </header>

      <div className="mx-auto max-w-[1600px] px-5 py-8 lg:px-8">
        <section className="mb-8">
          <p className="mb-2 text-xs font-bold uppercase tracking-[0.25em] text-cyan-500">
            Generative AI Platform
          </p>
          <h1 className="text-3xl font-bold tracking-tight text-white">
            Evaluation Lab
          </h1>
          <p className="mt-2 max-w-3xl text-sm leading-6 text-slate-400">
            Run the same test prompts against multiple configured models.
            Compare responses, latency, token usage, and transparent
            phrase-match checks across saved evaluation runs.
          </p>
        </section>

        {error && (
          <div className="mb-5 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-rose-800/70 bg-rose-950/30 p-4">
            <p className="text-sm text-rose-300">{error}</p>
            <button
              type="button"
              onClick={() => setError("")}
              className="text-xs font-semibold text-rose-200 hover:text-white"
            >
              Dismiss
            </button>
          </div>
        )}

        {notice && (
          <div className="mb-5 rounded-xl border border-emerald-800/70 bg-emerald-950/30 p-4 text-sm text-emerald-300">
            {notice}
          </div>
        )}

        <div className="grid items-start gap-6 xl:grid-cols-[minmax(0,1.55fr)_minmax(320px,0.8fr)]">
          <section className="rounded-2xl border border-slate-800 bg-[#0b111b] p-5 lg:p-6">
            <div className="mb-6 flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-lg font-bold text-white">Create evaluation</h2>
                <p className="mt-1 text-xs text-slate-500">
                  Configure models and a reusable test set.
                </p>
              </div>
              <span className="rounded-full border border-slate-700 px-3 py-1 text-[11px] text-slate-400">
                2–3 models · 1–5 cases
              </span>
            </div>

            <form onSubmit={submitRun} className="space-y-6">
              <div>
                <label
                  htmlFor="run-name"
                  className="mb-2 block text-xs font-semibold text-slate-400"
                >
                  Evaluation run name
                </label>
                <input
                  id="run-name"
                  value={runName}
                  onChange={(event) => setRunName(event.target.value)}
                  maxLength={120}
                  required
                  className="w-full rounded-lg border border-slate-700 bg-[#080d16] px-4 py-3 text-sm text-slate-200 outline-none focus:border-cyan-600"
                />
              </div>

              <div>
                <div className="mb-3 flex items-center justify-between gap-3">
                  <label className="text-xs font-semibold text-slate-400">
                    Select models
                  </label>
                  <span className="text-[11px] text-slate-500">
                    {selectedModels.length}/3 selected
                  </span>
                </div>

                {modelsLoading ? (
                  <p className="rounded-lg border border-slate-800 p-4 text-sm text-slate-500">
                    Loading configured models...
                  </p>
                ) : modelsError ? (
                  <div className="rounded-lg border border-rose-800/60 bg-rose-950/20 p-4">
                    <p className="text-sm text-rose-300">{modelsError}</p>
                    <button
                      type="button"
                      onClick={() => void loadModels()}
                      className="mt-2 text-xs font-semibold text-cyan-300"
                    >
                      Retry
                    </button>
                  </div>
                ) : selectableModels.length < 2 ? (
                  <p className="rounded-lg border border-amber-800/60 bg-amber-950/20 p-4 text-sm text-amber-300">
                    At least two selectable models must be configured.
                  </p>
                ) : (
                  <div className="grid gap-2 md:grid-cols-2">
                    {selectableModels.map((model) => {
                      const checked = selectedModels.includes(model.id);
                      const disabled = !checked && selectedModels.length >= 3;

                      return (
                        <label
                          key={model.id}
                          className={`flex cursor-pointer items-start gap-3 rounded-xl border p-3 transition ${
                            checked
                              ? "border-cyan-700 bg-cyan-950/20"
                              : "border-slate-800 bg-[#080d16] hover:border-slate-600"
                          } ${disabled ? "cursor-not-allowed opacity-40" : ""}`}
                        >
                          <input
                            type="checkbox"
                            checked={checked}
                            disabled={disabled}
                            onChange={() => toggleModel(model.id)}
                            className="mt-1 accent-cyan-500"
                          />
                          <span className="min-w-0">
                            <span className="block break-all text-sm font-semibold text-slate-200">
                              {model.name || model.id}
                            </span>
                            <span className="mt-1 block break-all text-[11px] text-slate-500">
                              {model.id}
                            </span>
                            <span className="mt-1 block text-[11px] text-cyan-500">
                              {model.role.replaceAll("_", " ")}
                            </span>
                          </span>
                        </label>
                      );
                    })}
                  </div>
                )}
              </div>

              <div className="space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <h3 className="text-sm font-bold text-slate-200">
                      Test cases
                    </h3>
                    <p className="mt-1 text-xs text-slate-500">
                      Each case runs once against every selected model.
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={addCase}
                    disabled={cases.length >= 5}
                    className="rounded-lg border border-cyan-800 px-3 py-2 text-xs font-semibold text-cyan-300 transition hover:bg-cyan-950/30 disabled:cursor-not-allowed disabled:opacity-40"
                  >
                    + Add test case
                  </button>
                </div>

                {cases.map((item, index) => (
                  <div
                    key={item.id}
                    className="rounded-xl border border-slate-800 bg-[#080d16] p-4"
                  >
                    <div className="mb-4 flex items-center justify-between gap-3">
                      <h4 className="text-sm font-semibold text-slate-200">
                        Test case {index + 1}
                      </h4>
                      {cases.length > 1 && (
                        <button
                          type="button"
                          onClick={() => removeCase(index)}
                          className="text-xs font-medium text-rose-400 hover:text-rose-300"
                        >
                          Remove
                        </button>
                      )}
                    </div>

                    <div className="grid gap-3 md:grid-cols-2">
                      <div className="md:col-span-2">
                        <label
                          htmlFor={`case-name-${index}`}
                          className="mb-2 block text-xs font-semibold text-slate-400"
                        >
                          Case name
                        </label>
                        <input
                          id={`case-name-${index}`}
                          value={item.name}
                          onChange={(event) =>
                            updateCase(index, "name", event.target.value)
                          }
                          maxLength={120}
                          required
                          className="w-full rounded-lg border border-slate-700 bg-[#0b111b] px-3 py-2.5 text-sm text-slate-200 outline-none focus:border-cyan-600"
                        />
                      </div>

                      <div className="md:col-span-2">
                        <label
                          htmlFor={`case-prompt-${index}`}
                          className="mb-2 block text-xs font-semibold text-slate-400"
                        >
                          Test prompt
                        </label>
                        <textarea
                          id={`case-prompt-${index}`}
                          value={item.prompt}
                          onChange={(event) =>
                            updateCase(index, "prompt", event.target.value)
                          }
                          maxLength={12000}
                          required
                          rows={4}
                          placeholder="Enter the prompt that every selected model should answer..."
                          className="w-full resize-y rounded-lg border border-slate-700 bg-[#0b111b] px-3 py-3 text-sm leading-6 text-slate-200 outline-none placeholder:text-slate-600 focus:border-cyan-600"
                        />
                      </div>

                      <div>
                        <label
                          htmlFor={`case-phrases-${index}`}
                          className="mb-2 block text-xs font-semibold text-slate-400"
                        >
                          Required phrases
                        </label>
                        <textarea
                          id={`case-phrases-${index}`}
                          value={item.requiredPhrases}
                          onChange={(event) =>
                            updateCase(index, "requiredPhrases", event.target.value)
                          }
                          rows={3}
                          placeholder={"One phrase per line\nExample: programming language"}
                          className="w-full resize-y rounded-lg border border-slate-700 bg-[#0b111b] px-3 py-3 text-sm leading-6 text-slate-200 outline-none placeholder:text-slate-600 focus:border-cyan-600"
                        />
                        <p className="mt-1 text-[11px] text-slate-600">
                          Maximum 20 non-empty phrases per case.
                        </p>
                      </div>

                      <div>
                        <label
                          htmlFor={`case-reference-${index}`}
                          className="mb-2 block text-xs font-semibold text-slate-400"
                        >
                          Reference answer (optional)
                        </label>
                        <textarea
                          id={`case-reference-${index}`}
                          value={item.referenceAnswer}
                          onChange={(event) =>
                            updateCase(index, "referenceAnswer", event.target.value)
                          }
                          maxLength={12000}
                          rows={3}
                          placeholder="Stored for human review; not automatically scored."
                          className="w-full resize-y rounded-lg border border-slate-700 bg-[#0b111b] px-3 py-3 text-sm leading-6 text-slate-200 outline-none placeholder:text-slate-600 focus:border-cyan-600"
                        />
                      </div>
                    </div>
                  </div>
                ))}
              </div>

              <div className="rounded-xl border border-slate-800 bg-[#080d16] p-4">
                <h3 className="mb-4 text-sm font-bold text-slate-200">
                  Generation settings
                </h3>
                <div className="grid gap-4 md:grid-cols-2">
                  <div>
                    <label
                      htmlFor="temperature"
                      className="mb-2 flex items-center justify-between text-xs font-semibold text-slate-400"
                    >
                      Temperature
                      <span className="text-cyan-300">{temperature.toFixed(1)}</span>
                    </label>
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
                      className="w-full accent-cyan-500"
                    />
                  </div>
                  <div>
                    <label
                      htmlFor="max-tokens"
                      className="mb-2 block text-xs font-semibold text-slate-400"
                    >
                      Maximum output tokens
                    </label>
                    <input
                      id="max-tokens"
                      type="number"
                      min="1"
                      max="8192"
                      value={maxOutputTokens}
                      onChange={(event) =>
                        setMaxOutputTokens(Number(event.target.value))
                      }
                      required
                      className="w-full rounded-lg border border-slate-700 bg-[#0b111b] px-3 py-2.5 text-sm text-slate-200 outline-none focus:border-cyan-600"
                    />
                  </div>
                  <div className="md:col-span-2">
                    <label
                      htmlFor="system-instruction"
                      className="mb-2 block text-xs font-semibold text-slate-400"
                    >
                      System instruction (optional)
                    </label>
                    <textarea
                      id="system-instruction"
                      value={systemInstruction}
                      onChange={(event) => setSystemInstruction(event.target.value)}
                      maxLength={4000}
                      rows={2}
                      placeholder="Use the same system instruction for every model..."
                      className="w-full resize-y rounded-lg border border-slate-700 bg-[#0b111b] px-3 py-3 text-sm text-slate-200 outline-none placeholder:text-slate-600 focus:border-cyan-600"
                    />
                  </div>
                </div>
              </div>

              <div className="rounded-xl border border-amber-900/50 bg-amber-950/10 p-3 text-xs leading-5 text-amber-200/80">
                Each test case is sent sequentially to each selected model.
                A run can make up to 15 model calls. Explicit model selection
                is used; automatic fallback is not part of this comparison.
              </div>

              <button
                type="submit"
                disabled={
                  isSubmitting ||
                  modelsLoading ||
                  selectedModels.length < 2 ||
                  selectedModels.length > 3 ||
                  selectableModels.length < 2 ||
                  cases.some((item) => !item.name.trim() || !item.prompt.trim()) ||
                  !runName.trim() ||
                  maxOutputTokens < 1 ||
                  maxOutputTokens > 8192
                }
                className="inline-flex w-full items-center justify-center gap-2 rounded-xl border border-cyan-500/50 bg-cyan-500/10 px-5 py-3.5 text-sm font-bold text-cyan-200 transition hover:bg-cyan-500/20 disabled:cursor-not-allowed disabled:opacity-40"
              >
                {isSubmitting ? (
                  <>
                    <span className="h-4 w-4 animate-spin rounded-full border-2 border-cyan-900 border-t-cyan-300" />
                    Running sequential evaluations...
                  </>
                ) : (
                  "Run model comparison"
                )}
              </button>
            </form>
          </section>

          <aside className="space-y-6">
            <section className="rounded-2xl border border-slate-800 bg-[#0b111b] p-5">
              <div className="mb-4 flex items-center justify-between gap-3">
                <div>
                  <h2 className="text-base font-bold text-white">
                    Evaluation history
                  </h2>
                  <p className="mt-1 text-xs text-slate-500">
                    Your 30 most recent runs
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => void loadRuns()}
                  disabled={historyLoading}
                  className="rounded-lg border border-slate-700 px-3 py-2 text-xs font-semibold text-slate-300 hover:border-cyan-700 hover:text-cyan-300 disabled:opacity-40"
                >
                  Refresh
                </button>
              </div>

              {historyLoading ? (
                <p className="py-8 text-center text-sm text-slate-500">
                  Loading evaluation history...
                </p>
              ) : runs.length === 0 ? (
                <div className="rounded-xl border border-dashed border-slate-800 px-4 py-8 text-center">
                  <p className="text-sm font-medium text-slate-300">
                    No evaluation runs yet
                  </p>
                  <p className="mt-2 text-xs leading-5 text-slate-500">
                    Create a comparison to start building your evaluation history.
                  </p>
                </div>
              ) : (
                <div className="max-h-[620px] space-y-2 overflow-y-auto pr-1">
                  {runs.map((run) => (
                    <button
                      key={run.id}
                      type="button"
                      onClick={() => void loadRunDetail(run.id)}
                      className={`w-full rounded-xl border p-3 text-left transition ${
                        selectedRun?.id === run.id
                          ? "border-cyan-700 bg-cyan-950/20"
                          : "border-slate-800 bg-[#080d16] hover:border-slate-600"
                      }`}
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="text-sm font-semibold text-slate-200">
                          {run.name}
                        </span>
                        <StatusLabel status={run.status} />
                      </div>
                      <p className="mt-2 text-[11px] text-slate-500">
                        {formatDate(run.created_at)}
                      </p>
                      <div className="mt-2 flex flex-wrap gap-2 text-[11px] text-slate-400">
                        <span>{run.selected_models.length} models</span>
                        <span>·</span>
                        <span>{run.total_cases} cases</span>
                        <span>·</span>
                        <span>{run.total_results} results</span>
                      </div>
                    </button>
                  ))}
                </div>
              )}
            </section>

            <section className="rounded-2xl border border-slate-800 bg-[#0b111b] p-5">
              <h2 className="text-sm font-bold text-white">
                Scoring methodology
              </h2>
              <p className="mt-2 text-xs leading-5 text-slate-400">
                Required phrases are matched case-insensitively against each
                response. The score is the percentage of phrases found, with
                80% used as the pass threshold.
              </p>
              <p className="mt-3 text-xs leading-5 text-slate-500">
                This is a deterministic text check, not a semantic quality
                assessment. Reference answers are stored for manual review and
                are not automatically scored. No AI judge calls are made.
              </p>
            </section>
          </aside>
        </div>

        <section className="mt-8 rounded-2xl border border-slate-800 bg-[#0b111b] p-5 lg:p-6">
          <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-lg font-bold text-white">
                Comparison results
              </h2>
              <p className="mt-1 text-xs text-slate-500">
                Select a saved run from history to inspect its model responses.
              </p>
            </div>
            {selectedRun && <StatusLabel status={selectedRun.status} />}
          </div>

          {detailLoading ? (
            <div className="py-12 text-center text-sm text-slate-500">
              Loading run details...
            </div>
          ) : !selectedRun ? (
            <div className="rounded-xl border border-dashed border-slate-800 px-4 py-12 text-center">
              <p className="text-sm text-slate-400">
                No evaluation run selected.
              </p>
            </div>
          ) : (
            <>
              <div className="mb-6">
                <h3 className="text-base font-bold text-slate-100">
                  {selectedRun.name}
                </h3>
                <p className="mt-1 text-xs text-slate-500">
                  Created {formatDate(selectedRun.created_at)}
                  {selectedRun.completed_at
                    ? ` · Completed ${formatDate(selectedRun.completed_at)}`
                    : ""}
                </p>
                <div className="mt-4 grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
                  <Metric
                    label="Selected models"
                    value={String(selectedRun.selected_models.length)}
                  />
                  <Metric
                    label="Test cases"
                    value={String(selectedRun.total_cases)}
                  />
                  <Metric
                    label="Results recorded"
                    value={String(selectedRun.total_results)}
                  />
                  <Metric
                    label="Failed / timed out"
                    value={String(selectedRun.failed_results)}
                  />
                </div>
              </div>

              <div className="space-y-6">
                {resultGroups.map(({ testCase, results }) => (
                  <div
                    key={testCase.id}
                    className="overflow-hidden rounded-xl border border-slate-800"
                  >
                    <div className="border-b border-slate-800 bg-[#080d16] p-4">
                      <h3 className="text-sm font-bold text-slate-200">
                        {testCase.name}
                      </h3>
                      <p className="mt-2 whitespace-pre-wrap text-xs leading-5 text-slate-400">
                        {testCase.prompt}
                      </p>
                      {testCase.required_phrases.length > 0 && (
                        <div className="mt-3 flex flex-wrap gap-1.5">
                          {testCase.required_phrases.map((phrase) => (
                            <span
                              key={phrase}
                              className="rounded-md border border-slate-700 bg-slate-900 px-2 py-1 text-[10px] text-slate-400"
                            >
                              {phrase}
                            </span>
                          ))}
                        </div>
                      )}
                    </div>

                    <div className="grid gap-3 p-3 lg:grid-cols-2">
                      {selectedRun.selected_models.map((modelId) => {
                        const result = results.find(
                          (item) => item.model_id === modelId
                        );

                        return (
                          <article
                            key={modelId}
                            className="min-w-0 rounded-xl border border-slate-800 bg-[#080d16] p-4"
                          >
                            <div className="flex flex-wrap items-start justify-between gap-2">
                              <div className="min-w-0">
                                <h4 className="break-all text-sm font-bold text-slate-200">
                                  {modelId}
                                </h4>
                                <p className="mt-1 text-[11px] text-slate-500">
                                  Model comparison result
                                </p>
                              </div>
                              {result ? (
                                <StatusLabel status={result.status} />
                              ) : (
                                <StatusLabel status="failed" />
                              )}
                            </div>

                            {!result ? (
                              <p className="mt-4 text-xs text-slate-500">
                                No result was recorded for this model and test case.
                              </p>
                            ) : (
                              <>
                                <div className="mt-4 grid grid-cols-2 gap-2">
                                  <Metric
                                    label="Phrase score"
                                    value={
                                      result.score === null
                                        ? "Not scored"
                                        : `${result.score.toFixed(1)}%`
                                    }
                                  />
                                  <Metric
                                    label="Pass check"
                                    value={
                                      result.passed === null
                                        ? "Not evaluated"
                                        : result.passed
                                          ? "Passed"
                                          : "Below threshold"
                                    }
                                  />
                                  <Metric
                                    label="Latency"
                                    value={formatDuration(result.duration_ms)}
                                  />
                                  <Metric
                                    label="Total tokens"
                                    value={formatTokens(result.total_tokens)}
                                  />
                                </div>

                                {result.response ? (
                                  <div className="mt-4">
                                    <h5 className="mb-2 text-xs font-semibold text-slate-400">
                                      Model response
                                    </h5>
                                    <div className="max-h-80 overflow-y-auto whitespace-pre-wrap rounded-lg border border-slate-800 bg-[#0b111b] p-3 text-xs leading-6 text-slate-300">
                                      {result.response}
                                    </div>
                                  </div>
                                ) : (
                                  <div className="mt-4 rounded-lg border border-rose-900/50 bg-rose-950/20 p-3">
                                    <p className="text-xs font-semibold text-rose-300">
                                      {result.status === "timeout"
                                        ? "Model request timed out."
                                        : "Model request failed."}
                                    </p>
                                    {result.error_category && (
                                      <p className="mt-1 text-[11px] text-rose-200/70">
                                        Category: {result.error_category}
                                      </p>
                                    )}
                                  </div>
                                )}

                                {result.matched_phrases.length > 0 && (
                                  <div className="mt-4">
                                    <p className="mb-2 text-[11px] font-semibold text-emerald-400">
                                      Matched phrases
                                    </p>
                                    <div className="flex flex-wrap gap-1.5">
                                      {result.matched_phrases.map((phrase) => (
                                        <span
                                          key={phrase}
                                          className="rounded-md border border-emerald-900/70 bg-emerald-950/20 px-2 py-1 text-[10px] text-emerald-300"
                                        >
                                          {phrase}
                                        </span>
                                      ))}
                                    </div>
                                  </div>
                                )}

                                {result.missing_phrases.length > 0 && (
                                  <div className="mt-3">
                                    <p className="mb-2 text-[11px] font-semibold text-rose-400">
                                      Missing phrases
                                    </p>
                                    <div className="flex flex-wrap gap-1.5">
                                      {result.missing_phrases.map((phrase) => (
                                        <span
                                          key={phrase}
                                          className="rounded-md border border-rose-900/70 bg-rose-950/20 px-2 py-1 text-[10px] text-rose-300"
                                        >
                                          {phrase}
                                        </span>
                                      ))}
                                    </div>
                                  </div>
                                )}

                                {result.reference_answer && (
                                  <details className="mt-4 rounded-lg border border-slate-800 bg-[#0b111b] p-3">
                                    <summary className="cursor-pointer text-xs font-semibold text-slate-400 hover:text-slate-200">
                                      View reference answer
                                    </summary>
                                    <p className="mt-3 whitespace-pre-wrap text-xs leading-6 text-slate-400">
                                      {result.reference_answer}
                                    </p>
                                  </details>
                                )}

                                <div className="mt-4 flex flex-wrap gap-x-4 gap-y-1 border-t border-slate-800 pt-3 text-[10px] text-slate-600">
                                  <span>
                                    Input: {formatTokens(result.input_tokens)}
                                  </span>
                                  <span>
                                    Output: {formatTokens(result.output_tokens)}
                                  </span>
                                  <span>
                                    Generation:{" "}
                                    {result.generation_id
                                      ? result.generation_id.slice(0, 8)
                                      : "—"}
                                  </span>
                                </div>
                              </>
                            )}
                          </article>
                        );
                      })}
                    </div>
                  </div>
                ))}
              </div>
            </>
          )}
        </section>
      </div>
    </main>
  );
}