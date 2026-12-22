
"use client";

import { useCallback, useEffect, useState } from "react";
import Link from "next/link";

const API_URL =
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

type EvaluationResult = {
  id?: number;
  case_id: string;
  agent: string;
  score: number;
  passed: boolean;
  matched_behaviors: string[];
  missing_behaviors: string[];
  generated_response: string;
  created_at?: string;
};

type EvaluationAnalytics = {
  agent: string;
  total_evaluations: number;
  passed_evaluations: number;
  failed_evaluations: number;
  pass_rate: number;
  average_score: number;
};

type EvaluationRun = {
  agent: string;
  total_cases: number;
  passed_cases: number;
  failed_cases: number;
  average_score: number;
  results: EvaluationResult[];
};

type CodeCorrectnessResult = {
  id?: number;
  run_id?: string;
  case_id: string;
  agent: string;
  category: string;
  passed: boolean;
  exit_code: number | null;
  output: string;
  timed_out: boolean;
  error: string | null;
  generated_code: string | null;
  generated_tests: string | null;
};

type CodeCorrectnessRun = {
  evaluation_type?: string;
  id?: string;
  run_id?: string;
  agent: string;
  execution_environment?: string;
  total_cases: number;
  passed_cases: number;
  failed_cases: number;
  pass_rate: number;
  average_run_pass_rate?: number;
  created_at?: string;
  results?: CodeCorrectnessResult[];
};

type HistoryResponse = {
  total_returned: number;
  limit: number;
  offset: number;
  results: EvaluationResult[];
};

type CodeHistoryResponse = {
  total: number;
  limit: number;
  offset: number;
  runs: CodeCorrectnessRun[];
};

type CodeEvaluationAnalytics = {
  total_runs: number;
  total_cases: number;
  passed_cases: number;
  failed_cases: number;
  overall_pass_rate: number;
  average_run_pass_rate: number;
  daily_trends: {
    evaluation_date: string;
    total_runs: number;
    total_cases: number;
    passed_cases: number;
    failed_cases: number;
  }[];
};

const navigationLinks = [
  { href: "/", label: "AI Workspace", icon: "⌘" },
  { href: "/history", label: "Workflow History", icon: "◷" },
  { href: "/analytics", label: "Performance Analytics", icon: "▥" },
  { href: "/evaluation", label: "Evaluation Dashboard", icon: "◉" },
];

function formatDate(value?: string) {
  if (!value) return "Date unavailable";

  const date = new Date(value);

  if (Number.isNaN(date.getTime())) {
    return "Date unavailable";
  }

  return date.toLocaleString();
}

function MetricCard({
  title,
  value,
  description,
  icon,
}: {
  title: string;
  value: string;
  description: string;
  icon: string;
}) {
  return (
    <div className="rounded-2xl border border-white/10 bg-[#0b0f18] p-5 transition hover:border-cyan-400/30">
      <div className="flex items-center justify-between">
        <p className="text-sm text-slate-400">{title}</p>

        <span className="flex h-9 w-9 items-center justify-center rounded-xl border border-cyan-400/20 bg-cyan-400/10 text-lg text-cyan-300">
          {icon}
        </span>
      </div>

      <p className="mt-5 text-3xl font-semibold tracking-tight text-slate-100">
        {value}
      </p>

      <p className="mt-2 text-xs text-slate-500">{description}</p>
    </div>
  );
}

function ScoreBar({ score }: { score: number }) {
  const safeScore = Math.min(100, Math.max(0, score));

  return (
    <div className="h-2 w-full overflow-hidden rounded-full bg-white/10">
      <div
        className={`h-full rounded-full transition-all duration-500 ${
          safeScore >= 80 ? "bg-cyan-400" : "bg-amber-400"
        }`}
        style={{ width: `${safeScore}%` }}
      />
    </div>
  );
}

function StatusBadge({ passed }: { passed: boolean }) {
  return (
    <div
      className={`rounded-full border px-3 py-1.5 text-xs font-medium ${
        passed
          ? "border-emerald-400/20 bg-emerald-400/10 text-emerald-300"
          : "border-red-400/20 bg-red-400/10 text-red-300"
      }`}
    >
      {passed ? "PASSED" : "FAILED"}
    </div>
  );
}

function BehaviorList({
  title,
  items,
  color,
}: {
  title: string;
  items: string[];
  color: "emerald" | "red";
}) {
  const styles =
    color === "emerald"
      ? "border-emerald-400/20 bg-emerald-400/5 text-emerald-200"
      : "border-red-400/20 bg-red-400/5 text-red-200";

  return (
    <div>
      <p
        className={`mb-3 text-xs font-semibold uppercase tracking-wider ${
          color === "emerald" ? "text-emerald-300" : "text-red-300"
        }`}
      >
        {title}
      </p>

      {items.length > 0 ? (
        <div className="flex flex-wrap gap-2">
          {items.map((item, index) => (
            <span
              key={`${item}-${index}`}
              className={`rounded-lg border px-2 py-1 text-xs ${styles}`}
            >
              {item}
            </span>
          ))}
        </div>
      ) : (
        <p className="text-xs text-slate-500">None.</p>
      )}
    </div>
  );
}

function EvaluationCard({
  result,
}: {
  result: EvaluationResult;
}) {
  const [expanded, setExpanded] = useState(false);

  return (
    <article className="rounded-2xl border border-white/10 bg-[#0b0f18] p-5 transition hover:border-cyan-400/20">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h3 className="font-medium text-slate-100">
              {result.case_id}
            </h3>

            <span className="rounded-full border border-white/10 bg-white/5 px-2 py-1 text-[10px] uppercase tracking-wider text-slate-400">
              {result.agent}
            </span>
          </div>

          <p className="mt-2 text-xs text-slate-500">
            {formatDate(result.created_at)}
          </p>
        </div>

        <StatusBadge passed={result.passed} />
      </div>

      <div className="mt-5">
        <div className="mb-2 flex items-center justify-between">
          <span className="text-xs text-slate-400">
            Behavior-marker score
          </span>

          <span className="text-sm font-semibold text-cyan-300">
            {result.score.toFixed(2)}%
          </span>
        </div>

        <ScoreBar score={result.score} />
      </div>

      <div className="mt-5 grid grid-cols-2 gap-3">
        <div className="rounded-xl border border-emerald-400/10 bg-emerald-400/[0.04] p-3">
          <p className="text-xs text-slate-500">Matched behaviors</p>
          <p className="mt-1 text-lg font-semibold text-emerald-300">
            {result.matched_behaviors.length}
          </p>
        </div>

        <div className="rounded-xl border border-red-400/10 bg-red-400/[0.04] p-3">
          <p className="text-xs text-slate-500">Missing behaviors</p>
          <p className="mt-1 text-lg font-semibold text-red-300">
            {result.missing_behaviors.length}
          </p>
        </div>
      </div>

      <button
        onClick={() => setExpanded((previous) => !previous)}
        className="mt-5 text-xs font-medium text-cyan-400 transition hover:text-cyan-200"
      >
        {expanded ? "Hide evaluation details ↑" : "View evaluation details ↓"}
      </button>

      {expanded && (
        <div className="mt-4 space-y-5 border-t border-white/10 pt-4">
          <BehaviorList
            title="Matched behaviors"
            items={result.matched_behaviors}
            color="emerald"
          />

          <BehaviorList
            title="Missing behaviors"
            items={result.missing_behaviors}
            color="red"
          />

          <div>
            <p className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-400">
              Generated response
            </p>

            <pre className="max-h-80 overflow-auto whitespace-pre-wrap rounded-xl border border-white/10 bg-[#080b12] p-4 text-xs leading-6 text-slate-300">
              {result.generated_response}
            </pre>
          </div>
        </div>
      )}
    </article>
  );
}

function CodeBlock({
  title,
  code,
}: {
  title: string;
  code: string | null;
}) {
  return (
    <div>
      <p className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-400">
        {title}
      </p>

      <pre className="max-h-96 overflow-auto whitespace-pre-wrap break-words rounded-xl border border-white/10 bg-[#080b12] p-4 text-xs leading-6 text-cyan-100">
        {code || "No code was generated."}
      </pre>
    </div>
  );
}

function CodeEvaluationCard({
  result,
}: {
  result: CodeCorrectnessResult;
}) {
  const [expanded, setExpanded] = useState(false);

  return (
    <article className="rounded-2xl border border-white/10 bg-[#0b0f18] p-5 transition hover:border-cyan-400/20">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h3 className="font-medium text-slate-100">
            {result.case_id}
          </h3>

          <p className="mt-2 text-xs capitalize text-slate-500">
            {result.category.replaceAll("_", " ")} · {result.agent} agent
          </p>
        </div>

        <StatusBadge passed={result.passed} />
      </div>

      <div className="mt-5 grid grid-cols-2 gap-3 md:grid-cols-3">
        <div className="rounded-xl border border-white/10 bg-white/[0.02] p-3">
          <p className="text-xs text-slate-500">Docker exit code</p>
          <p className="mt-1 text-lg font-semibold text-slate-200">
            {result.exit_code ?? "N/A"}
          </p>
        </div>

        <div className="rounded-xl border border-white/10 bg-white/[0.02] p-3">
          <p className="text-xs text-slate-500">Execution timeout</p>
          <p className="mt-1 text-lg font-semibold text-slate-200">
            {result.timed_out ? "Yes" : "No"}
          </p>
        </div>

        <div className="col-span-2 rounded-xl border border-white/10 bg-white/[0.02] p-3 md:col-span-1">
          <p className="text-xs text-slate-500">Test execution</p>
          <p
            className={`mt-1 text-lg font-semibold ${
              result.passed ? "text-emerald-300" : "text-red-300"
            }`}
          >
            {result.passed ? "Successful" : "Failed"}
          </p>
        </div>
      </div>

      {result.error && (
        <div className="mt-4 rounded-xl border border-red-400/20 bg-red-400/5 p-3">
          <p className="text-xs font-semibold text-red-300">
            Evaluation error
          </p>
          <p className="mt-2 whitespace-pre-wrap text-xs text-red-200/80">
            {result.error}
          </p>
        </div>
      )}

      <button
        onClick={() => setExpanded((previous) => !previous)}
        className="mt-5 text-xs font-medium text-cyan-400 transition hover:text-cyan-200"
      >
        {expanded ? "Hide execution details ↑" : "View execution details ↓"}
      </button>

      {expanded && (
        <div className="mt-5 space-y-5 border-t border-white/10 pt-5">
          <CodeBlock
            title="Generated Python solution"
            code={result.generated_code}
          />

          <CodeBlock
            title="Testing Agent generated pytest tests"
            code={result.generated_tests}
          />

          <div>
            <p className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-400">
              Docker / pytest execution output
            </p>

            <pre className="max-h-80 overflow-auto whitespace-pre-wrap rounded-xl border border-white/10 bg-[#080b12] p-4 text-xs leading-6 text-slate-300">
              {result.output || "No execution output available."}
            </pre>
          </div>
        </div>
      )}
    </article>
  );
}

function EmptyState({ message }: { message: string }) {
  return (
    <div className="rounded-2xl border border-dashed border-white/10 bg-[#0b0f18] px-6 py-12 text-center">
      <div className="mx-auto flex h-14 w-14 items-center justify-center rounded-2xl border border-cyan-400/20 bg-cyan-400/10 text-2xl text-cyan-300">
        ◉
      </div>

      <h4 className="mt-5 font-medium text-slate-200">
        Nothing to display yet
      </h4>

      <p className="mx-auto mt-2 max-w-md text-sm leading-6 text-slate-500">
        {message}
      </p>
    </div>
  );
}

export default function EvaluationDashboard() {
  const [analytics, setAnalytics] =
    useState<EvaluationAnalytics | null>(null);

  const [results, setResults] = useState<EvaluationResult[]>([]);

  const [latestRun, setLatestRun] =
    useState<EvaluationRun | null>(null);

  const [codeRun, setCodeRun] =
    useState<CodeCorrectnessRun | null>(null);

  const [codeAnalytics, setCodeAnalytics] =
    useState<CodeEvaluationAnalytics | null>(null);

  const [codeHistory, setCodeHistory] =
    useState<CodeCorrectnessRun[]>([]);

  const [selectedRunId, setSelectedRunId] =
    useState<string | null>(null);

  const [selectedHistoricalRun, setSelectedHistoricalRun] =
    useState<CodeCorrectnessRun | null>(null);

  const [isLoading, setIsLoading] = useState(true);

  const [historyLoading, setHistoryLoading] = useState(false);

  const [runningMode, setRunningMode] = useState<
    "coding" | "correctness" | null
  >(null);

  const [historyPage, setHistoryPage] = useState(0);

  const [historyTotal, setHistoryTotal] = useState(0);

  const [error, setError] = useState("");

  const HISTORY_PAGE_SIZE = 10;

  const loadDashboard = useCallback(async () => {
    const [
      analyticsResponse,
      historyResponse,
      codeAnalyticsResponse,
      codeHistoryResponse,
    ] = await Promise.all([
      fetch(`${API_URL}/api/evaluation/analytics`),
      fetch(`${API_URL}/api/evaluation/history?limit=20&offset=0`),
      fetch(`${API_URL}/api/evaluation/code-correctness/analytics`),
      fetch(
        `${API_URL}/api/evaluation/code-correctness/history?limit=${HISTORY_PAGE_SIZE}&offset=${historyPage * HISTORY_PAGE_SIZE}`
      ),
    ]);

    if (
      !analyticsResponse.ok ||
      !historyResponse.ok ||
      !codeAnalyticsResponse.ok ||
      !codeHistoryResponse.ok
    ) {
      throw new Error("Unable to load evaluation dashboard data.");
    }

    const [
      analyticsData,
      historyData,
      codeAnalyticsData,
      codeHistoryData,
    ] = await Promise.all([
      analyticsResponse.json() as Promise<EvaluationAnalytics>,
      historyResponse.json() as Promise<HistoryResponse>,
      codeAnalyticsResponse.json() as Promise<CodeEvaluationAnalytics>,
      codeHistoryResponse.json() as Promise<CodeHistoryResponse>,
    ]);

    setAnalytics(analyticsData);
    setResults(historyData.results || []);
    setCodeAnalytics(codeAnalyticsData);
    setCodeHistory(codeHistoryData.runs || []);
    setHistoryTotal(codeHistoryData.total || 0);
  }, [historyPage]);

  const loadHistoricalRun = useCallback(async (runId: string) => {
    setHistoryLoading(true);
    setError("");

    try {
      const response = await fetch(
        `${API_URL}/api/evaluation/code-correctness/history/${encodeURIComponent(runId)}`
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          data.detail || "Unable to load the selected evaluation run."
        );
      }

      setSelectedHistoricalRun(data as CodeCorrectnessRun);
      setSelectedRunId(runId);
      setCodeRun(null);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Unable to load historical evaluation."
      );
    } finally {
      setHistoryLoading(false);
    }
  }, []);

  useEffect(() => {
    async function initialize() {
      try {
        await loadDashboard();
      } catch (err) {
        setError(
          err instanceof Error
            ? err.message
            : "Failed to load evaluation data."
        );
      } finally {
        setIsLoading(false);
      }
    }

    initialize();
  }, [loadDashboard]);

  async function runMarkerEvaluation() {
    if (runningMode) return;

    setRunningMode("coding");
    setError("");
    setLatestRun(null);

    try {
      const response = await fetch(
        `${API_URL}/api/evaluation/coding`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
        }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          data.detail || "The marker evaluation could not be completed."
        );
      }

      setLatestRun(data as EvaluationRun);

      await loadDashboard();
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "An unexpected error occurred."
      );
    } finally {
      setRunningMode(null);
    }
  }

  async function runCodeCorrectnessEvaluation() {
    if (runningMode) return;

    setRunningMode("correctness");
    setError("");
    setCodeRun(null);
    setSelectedHistoricalRun(null);
    setSelectedRunId(null);

    try {
      const response = await fetch(
        `${API_URL}/api/evaluation/code-correctness`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
        }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          data.detail ||
            "The executable code evaluation could not be completed."
        );
      }

      setCodeRun(data as CodeCorrectnessRun);

      await loadDashboard();
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "An unexpected error occurred."
      );
    } finally {
      setRunningMode(null);
    }
  }

  const displayedCodeRun =
    codeRun || selectedHistoricalRun;

  const displayedCodeResults =
    displayedCodeRun?.results || [];

  const displayedPassRate =
    displayedCodeRun?.pass_rate ?? 0;

  const totalHistoryPages = Math.ceil(
    historyTotal / HISTORY_PAGE_SIZE
  );

  return (
    <main className="min-h-screen bg-[#080b12] text-slate-100">
      <header className="border-b border-white/10 bg-[#0b0f18]">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-5 px-5 py-5 md:px-8">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-cyan-400/20 bg-cyan-400/10 text-xl text-cyan-300">
              ⚡
            </div>

            <div>
              <h1 className="glow-logo font-semibold tracking-wide">
                DevForge AI
              </h1>

              <p className="text-xs text-slate-500">
                Agent Evaluation Dashboard
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <div className="flex items-center gap-2 rounded-full border border-emerald-400/20 bg-emerald-400/5 px-3 py-1.5 text-xs text-emerald-300">
              <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
              Evaluation service
            </div>

            <Link
              href="/"
              className="rounded-lg border border-cyan-400/20 bg-cyan-400/10 px-3 py-2 text-xs font-semibold text-cyan-300 transition hover:bg-cyan-400/20"
            >
              &larr; Back to Home
            </Link>
          </div>
        </div>
      </header>

      <div className="mx-auto max-w-7xl px-5 py-8 md:px-8">
        <nav className="mb-9 flex flex-wrap gap-2">
          {navigationLinks.map((item) => {
            const active = item.href === "/evaluation";

            return (
              <Link
                key={item.href}
                href={item.href}
                className={`rounded-lg border px-3 py-2 text-xs transition ${
                  active
                    ? "border-cyan-400/30 bg-cyan-400/10 text-cyan-300"
                    : "border-white/10 text-slate-400 hover:border-cyan-400/30 hover:text-cyan-300"
                }`}
              >
                <span className="mr-2">{item.icon}</span>
                {item.label}
              </Link>
            );
          })}
        </nav>

        <section className="mb-8">
          <p className="mb-3 text-xs font-semibold uppercase tracking-[0.2em] text-cyan-400">
            QUALITY ASSURANCE / AI OBSERVABILITY
          </p>

          <h2 className="text-3xl font-semibold tracking-tight md:text-4xl">
            Agent Evaluation
          </h2>

          <p className="mt-3 max-w-2xl text-sm leading-6 text-slate-400">
            Evaluate AI agent response quality and executable code
            correctness. Track historical evaluation runs, compare
            outcomes and inspect generated tests and Docker execution.
          </p>
        </section>

        <section className="mb-8 grid grid-cols-1 gap-4 lg:grid-cols-2">
          <div className="rounded-2xl border border-white/10 bg-[#0b0f18] p-5">
            <div className="flex items-center gap-3">
              <span className="flex h-10 w-10 items-center justify-center rounded-xl border border-cyan-400/20 bg-cyan-400/10 text-lg text-cyan-300">
                ◉
              </span>

              <div>
                <h3 className="font-semibold text-slate-100">
                  Behavior-marker evaluation
                </h3>

                <p className="mt-1 text-xs text-slate-500">
                  Expected behavior matching · 80% pass threshold
                </p>
              </div>
            </div>

            <p className="mt-4 text-sm leading-6 text-slate-400">
              Checks generated AI responses against predefined expected
              behavior markers.
            </p>

            <button
              onClick={runMarkerEvaluation}
              disabled={runningMode !== null || isLoading}
              className="glow-interactive mt-5 flex w-full items-center justify-center gap-2 rounded-xl bg-cyan-400 px-5 py-3 text-sm font-semibold text-slate-950 transition hover:bg-cyan-300 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {runningMode === "coding" ? (
                <>
                  <span className="h-4 w-4 animate-spin rounded-full border-2 border-slate-950/30 border-t-slate-950" />
                  Running evaluation...
                </>
              ) : (
                "Run coding evaluation"
              )}
            </button>
          </div>

          <div className="rounded-2xl border border-cyan-400/20 bg-cyan-400/[0.035] p-5">
            <div className="flex items-center gap-3">
              <span className="flex h-10 w-10 items-center justify-center rounded-xl border border-cyan-400/20 bg-cyan-400/10 text-lg text-cyan-300">
                ⌘
              </span>

              <div>
                <h3 className="font-semibold text-slate-100">
                  Executable code correctness
                </h3>

                <p className="mt-1 text-xs text-slate-500">
                  Gemini + Testing Agent + Docker
                </p>
              </div>
            </div>

            <p className="mt-4 text-sm leading-6 text-slate-400">
              Generates Python solutions, creates independent pytest
              tests and executes them inside the Docker test environment.
            </p>

            <button
              onClick={runCodeCorrectnessEvaluation}
              disabled={runningMode !== null || isLoading}
              className="glow-interactive mt-5 flex w-full items-center justify-center gap-2 rounded-xl border border-cyan-400/30 bg-cyan-400/10 px-5 py-3 text-sm font-semibold text-cyan-300 transition hover:bg-cyan-400/20 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {runningMode === "correctness" ? (
                <>
                  <span className="h-4 w-4 animate-spin rounded-full border-2 border-cyan-300/30 border-t-cyan-300" />
                  Generating and executing tests...
                </>
              ) : (
                "Run code correctness evaluation"
              )}
            </button>
          </div>
        </section>

        {error && (
          <div className="mb-6 rounded-xl border border-red-400/20 bg-red-400/5 p-4 text-sm text-red-300">
            <p className="font-medium">Dashboard error</p>
            <p className="mt-1 text-red-200/70">{error}</p>

            <button
              onClick={() => {
                setError("");
                setIsLoading(true);

                loadDashboard()
                  .catch((err) => {
                    setError(
                      err instanceof Error
                        ? err.message
                        : "Unable to refresh dashboard."
                    );
                  })
                  .finally(() => setIsLoading(false));
              }}
              className="mt-3 text-xs underline underline-offset-4"
            >
              Retry loading dashboard
            </button>
          </div>
        )}

        {latestRun && (
          <section className="mb-8 rounded-2xl border border-cyan-400/20 bg-cyan-400/[0.04] p-5">
            <p className="text-xs font-semibold uppercase tracking-wider text-cyan-400">
              Latest marker evaluation completed
            </p>

            <h3 className="mt-2 text-lg font-semibold text-slate-100">
              Coding Agent results
            </h3>

            <div className="mt-5 grid grid-cols-2 gap-4 md:grid-cols-4">
              <div>
                <p className="text-xs text-slate-500">Average score</p>
                <p className="mt-1 text-2xl font-semibold text-cyan-300">
                  {latestRun.average_score.toFixed(2)}%
                </p>
              </div>

              <div>
                <p className="text-xs text-slate-500">Passed</p>
                <p className="mt-1 text-2xl font-semibold text-emerald-300">
                  {latestRun.passed_cases}
                </p>
              </div>

              <div>
                <p className="text-xs text-slate-500">Failed</p>
                <p className="mt-1 text-2xl font-semibold text-red-300">
                  {latestRun.failed_cases}
                </p>
              </div>

              <div>
                <p className="text-xs text-slate-500">Total cases</p>
                <p className="mt-1 text-2xl font-semibold text-slate-100">
                  {latestRun.total_cases}
                </p>
              </div>
            </div>
          </section>
        )}

        {codeRun && (
          <section className="mb-8 rounded-2xl border border-cyan-400/20 bg-cyan-400/[0.04] p-5">
            <p className="text-xs font-semibold uppercase tracking-wider text-cyan-400">
              Executable evaluation saved successfully
            </p>

            <h3 className="mt-2 text-lg font-semibold text-slate-100">
              Python code correctness results
            </h3>

            <p className="mt-2 break-all text-xs text-slate-500">
              Run ID: {codeRun.run_id}
            </p>

            <p className="mt-1 text-xs text-slate-500">
              Saved: {formatDate(codeRun.created_at)}
            </p>

            <div className="mt-5 grid grid-cols-2 gap-4 md:grid-cols-4">
              <div>
                <p className="text-xs text-slate-500">Pass rate</p>
                <p className="mt-1 text-2xl font-semibold text-cyan-300">
                  {codeRun.pass_rate.toFixed(2)}%
                </p>
              </div>

              <div>
                <p className="text-xs text-slate-500">Passed</p>
                <p className="mt-1 text-2xl font-semibold text-emerald-300">
                  {codeRun.passed_cases}
                </p>
              </div>

              <div>
                <p className="text-xs text-slate-500">Failed</p>
                <p className="mt-1 text-2xl font-semibold text-red-300">
                  {codeRun.failed_cases}
                </p>
              </div>

              <div>
                <p className="text-xs text-slate-500">Total cases</p>
                <p className="mt-1 text-2xl font-semibold text-slate-100">
                  {codeRun.total_cases}
                </p>
              </div>
            </div>

            <div className="mt-6">
              <div className="mb-2 flex justify-between text-xs">
                <span className="text-slate-400">
                  Executable test pass rate
                </span>

                <span className="font-semibold text-cyan-300">
                  {codeRun.pass_rate.toFixed(2)}%
                </span>
              </div>

              <ScoreBar score={codeRun.pass_rate} />
            </div>
          </section>
        )}

        <section>
          <div className="mb-4 flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-200">
              Behavior-marker evaluation overview
            </h3>

            <span className="text-xs text-slate-500">
              Persisted evaluation history
            </span>
          </div>

          {isLoading ? (
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
              {[1, 2, 3, 4].map((item) => (
                <div
                  key={item}
                  className="h-36 animate-pulse rounded-2xl border border-white/10 bg-[#0b0f18]"
                />
              ))}
            </div>
          ) : (
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
              <MetricCard
                title="Total evaluations"
                value={String(analytics?.total_evaluations ?? 0)}
                description="Saved evaluation cases"
                icon="◉"
              />

              <MetricCard
                title="Pass rate"
                value={`${(analytics?.pass_rate ?? 0).toFixed(2)}%`}
                description="Meeting the marker threshold"
                icon="✓"
              />

              <MetricCard
                title="Average score"
                value={`${(analytics?.average_score ?? 0).toFixed(2)}%`}
                description="Average behavior-marker score"
                icon="◈"
              />

              <MetricCard
                title="Failed evaluations"
                value={String(analytics?.failed_evaluations ?? 0)}
                description="Below the pass threshold"
                icon="!"
              />
            </div>
          )}
        </section>

        {!isLoading && analytics && (
          <section className="mt-8 rounded-2xl border border-white/10 bg-[#0b0f18] p-5">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h3 className="font-semibold text-slate-100">
                  Behavior-marker evaluation outcomes
                </h3>

                <p className="mt-1 text-xs text-slate-500">
                  Passed and failed persisted evaluation cases
                </p>
              </div>

              <p className="text-sm font-semibold text-cyan-300">
                {analytics.total_evaluations} total
              </p>
            </div>

            <div className="mt-5 flex h-3 overflow-hidden rounded-full bg-white/10">
              {analytics.total_evaluations > 0 && (
                <>
                  <div
                    className="bg-emerald-400 transition-all"
                    style={{ width: `${analytics.pass_rate}%` }}
                  />

                  <div
                    className="bg-red-400 transition-all"
                    style={{
                      width: `${100 - analytics.pass_rate}%`,
                    }}
                  />
                </>
              )}
            </div>

            <div className="mt-4 flex flex-wrap gap-6 text-xs">
              <div className="flex items-center gap-2 text-slate-400">
                <span className="h-2.5 w-2.5 rounded-full bg-emerald-400" />
                Passed: {analytics.passed_evaluations}
              </div>

              <div className="flex items-center gap-2 text-slate-400">
                <span className="h-2.5 w-2.5 rounded-full bg-red-400" />
                Failed: {analytics.failed_evaluations}
              </div>
            </div>
          </section>
        )}

        <section className="mt-10">
          <div className="mb-5">
            <p className="text-xs font-semibold uppercase tracking-wider text-cyan-400">
              EXECUTABLE EVALUATION / HISTORICAL ANALYTICS
            </p>

            <h3 className="mt-2 text-xl font-semibold text-slate-100">
              Code correctness analytics
            </h3>

            <p className="mt-1 text-xs text-slate-500">
              Aggregated metrics from persisted Docker evaluation runs.
            </p>
          </div>

          {isLoading ? (
            <div className="h-36 animate-pulse rounded-2xl border border-white/10 bg-[#0b0f18]" />
          ) : (
            <>
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
                <MetricCard
                  title="Evaluation runs"
                  value={String(codeAnalytics?.total_runs ?? 0)}
                  description="Persisted executable runs"
                  icon="◷"
                />

                <MetricCard
                  title="Overall pass rate"
                  value={`${(codeAnalytics?.overall_pass_rate ?? 0).toFixed(2)}%`}
                  description="All passed cases / all cases"
                  icon="✓"
                />

                <MetricCard
                  title="Average run pass rate"
                  value={`${(codeAnalytics?.average_run_pass_rate ?? 0).toFixed(2)}%`}
                  description="Average across individual runs"
                  icon="◈"
                />

                <MetricCard
                  title="Evaluated cases"
                  value={String(codeAnalytics?.total_cases ?? 0)}
                  description={`${codeAnalytics?.passed_cases ?? 0} passed · ${codeAnalytics?.failed_cases ?? 0} failed`}
                  icon="⌘"
                />
              </div>

              <div className="mt-5 rounded-2xl border border-white/10 bg-[#0b0f18] p-5">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <h4 className="font-medium text-slate-200">
                    Historical execution outcomes
                  </h4>

                  <span className="text-xs text-slate-500">
                    {codeAnalytics?.total_cases ?? 0} cases
                  </span>
                </div>

                <div className="mt-5 flex h-3 overflow-hidden rounded-full bg-white/10">
                  {(codeAnalytics?.total_cases ?? 0) > 0 && (
                    <>
                      <div
                        className="bg-emerald-400"
                        style={{
                          width: `${codeAnalytics?.overall_pass_rate ?? 0}%`,
                        }}
                      />

                      <div
                        className="bg-red-400"
                        style={{
                          width: `${100 - (codeAnalytics?.overall_pass_rate ?? 0)}%`,
                        }}
                      />
                    </>
                  )}
                </div>

                <div className="mt-4 flex flex-wrap gap-6 text-xs text-slate-400">
                  <span>
                    Passed: {codeAnalytics?.passed_cases ?? 0}
                  </span>

                  <span>
                    Failed: {codeAnalytics?.failed_cases ?? 0}
                  </span>
                </div>
              </div>

              <div className="mt-5 rounded-2xl border border-white/10 bg-[#0b0f18] p-5">
                <h4 className="font-medium text-slate-200">
                  Daily evaluation trends
                </h4>

                <p className="mt-1 text-xs text-slate-500">
                  Historical case pass rate grouped by evaluation date.
                </p>

                {codeAnalytics?.daily_trends.length ? (
                  <div className="mt-5 space-y-4">
                    {codeAnalytics.daily_trends.map((trend) => {
                      const rate =
                        trend.total_cases > 0
                          ? (trend.passed_cases / trend.total_cases) * 100
                          : 0;

                      return (
                        <div key={trend.evaluation_date}>
                          <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs">
                            <span className="text-slate-300">
                              {trend.evaluation_date}
                            </span>

                            <span className="text-slate-500">
                              {trend.total_runs} runs · {trend.total_cases} cases · {rate.toFixed(2)}%
                            </span>
                          </div>

                          <ScoreBar score={rate} />
                        </div>
                      );
                    })}
                  </div>
                ) : (
                  <p className="mt-5 text-sm text-slate-500">
                    No executable evaluation runs have been recorded yet.
                  </p>
                )}
              </div>
            </>
          )}
        </section>

        <section className="mt-10">
          <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
            <div>
              <p className="text-xs font-semibold uppercase tracking-wider text-cyan-400">
                PERSISTENT SQLITE STORAGE
              </p>

              <h3 className="mt-2 text-xl font-semibold text-slate-100">
                Executable evaluation history
              </h3>

              <p className="mt-1 text-xs text-slate-500">
                Select a saved run to inspect its generated solutions,
                pytest tests and Docker output.
              </p>
            </div>

            <span className="rounded-full border border-white/10 bg-white/5 px-3 py-1.5 text-xs text-slate-400">
              {historyTotal} saved runs
            </span>
          </div>

          {isLoading ? (
            <div className="rounded-2xl border border-white/10 bg-[#0b0f18] p-8 text-center text-sm text-slate-500">
              Loading executable evaluation history...
            </div>
          ) : codeHistory.length === 0 ? (
            <EmptyState message="Run an executable code evaluation to create your first persistent evaluation record." />
          ) : (
            <div className="grid grid-cols-1 gap-5 xl:grid-cols-[0.85fr_1.15fr]">
              <div className="space-y-3">
                {codeHistory.map((run) => {
                  const runId = run.id || run.run_id || "";
                  const selected = selectedRunId === runId;

                  return (
                    <button
                      key={runId}
                      onClick={() => loadHistoricalRun(runId)}
                      disabled={historyLoading}
                      className={`w-full rounded-2xl border p-4 text-left transition ${
                        selected
                          ? "border-cyan-400/40 bg-cyan-400/[0.07]"
                          : "border-white/10 bg-[#0b0f18] hover:border-cyan-400/30"
                      } disabled:opacity-60`}
                    >
                      <div className="flex flex-wrap items-center justify-between gap-3">
                        <span className="text-sm font-medium text-slate-200">
                          {formatDate(run.created_at)}
                        </span>

                        <StatusBadge
                          passed={run.failed_cases === 0}
                        />
                      </div>

                      <p className="mt-3 break-all font-mono text-[10px] text-slate-500">
                        {runId}
                      </p>

                      <div className="mt-4 grid grid-cols-3 gap-2 text-xs">
                        <div>
                          <p className="text-slate-500">Pass rate</p>
                          <p className="mt-1 font-semibold text-cyan-300">
                            {run.pass_rate.toFixed(2)}%
                          </p>
                        </div>

                        <div>
                          <p className="text-slate-500">Passed</p>
                          <p className="mt-1 font-semibold text-emerald-300">
                            {run.passed_cases}
                          </p>
                        </div>

                        <div>
                          <p className="text-slate-500">Failed</p>
                          <p className="mt-1 font-semibold text-red-300">
                            {run.failed_cases}
                          </p>
                        </div>
                      </div>

                      <p className="mt-3 text-xs text-slate-500">
                        {run.total_cases} evaluation cases · {run.agent} agent
                      </p>

                      <p className="mt-3 text-xs font-medium text-cyan-400">
                        {selected ? "Currently selected" : "View saved run →"}
                      </p>
                    </button>
                  );
                })}

                <div className="flex items-center justify-between gap-3 pt-2">
                  <button
                    onClick={() => setHistoryPage((page) => Math.max(0, page - 1))}
                    disabled={historyPage === 0 || historyLoading}
                    className="rounded-lg border border-white/10 px-3 py-2 text-xs text-slate-300 transition hover:border-cyan-400/30 disabled:cursor-not-allowed disabled:opacity-30"
                  >
                    ← Previous
                  </button>

                  <span className="text-xs text-slate-500">
                    Page {historyPage + 1} of {Math.max(1, totalHistoryPages)}
                  </span>

                  <button
                    onClick={() =>
                      setHistoryPage((page) =>
                        Math.min(Math.max(0, totalHistoryPages - 1), page + 1)
                      )
                    }
                    disabled={
                      historyPage + 1 >= totalHistoryPages ||
                      historyLoading
                    }
                    className="rounded-lg border border-white/10 px-3 py-2 text-xs text-slate-300 transition hover:border-cyan-400/30 disabled:cursor-not-allowed disabled:opacity-30"
                  >
                    Next →
                  </button>
                </div>
              </div>

              <div className="min-w-0">
                {historyLoading ? (
                  <div className="rounded-2xl border border-white/10 bg-[#0b0f18] p-10 text-center text-sm text-slate-500">
                    Loading saved evaluation details...
                  </div>
                ) : selectedHistoricalRun ? (
                  <div className="space-y-5">
                    <div className="rounded-2xl border border-cyan-400/20 bg-[#0b0f18] p-5">
                      <p className="text-xs font-semibold uppercase tracking-wider text-cyan-400">
                        Saved evaluation run
                      </p>

                      <h4 className="mt-2 font-semibold text-slate-100">
                        Evaluation details
                      </h4>

                      <p className="mt-2 break-all font-mono text-[10px] text-slate-500">
                        {selectedHistoricalRun.id}
                      </p>

                      <p className="mt-2 text-xs text-slate-500">
                        {formatDate(selectedHistoricalRun.created_at)}
                      </p>

                      <div className="mt-5 grid grid-cols-3 gap-3">
                        <div>
                          <p className="text-xs text-slate-500">Pass rate</p>
                          <p className="mt-1 text-lg font-semibold text-cyan-300">
                            {selectedHistoricalRun.pass_rate.toFixed(2)}%
                          </p>
                        </div>

                        <div>
                          <p className="text-xs text-slate-500">Passed</p>
                          <p className="mt-1 text-lg font-semibold text-emerald-300">
                            {selectedHistoricalRun.passed_cases}
                          </p>
                        </div>

                        <div>
                          <p className="text-xs text-slate-500">Failed</p>
                          <p className="mt-1 text-lg font-semibold text-red-300">
                            {selectedHistoricalRun.failed_cases}
                          </p>
                        </div>
                      </div>
                    </div>

                    <div className="space-y-4">
                      {(selectedHistoricalRun.results || []).map((result) => (
                        <CodeEvaluationCard
                          key={`${result.case_id}-${result.id ?? ""}`}
                          result={result}
                        />
                      ))}
                    </div>
                  </div>
                ) : (
                  <EmptyState message="Select an evaluation run from the history list to inspect its complete saved results." />
                )}
              </div>
            </div>
          )}
        </section>

        {displayedCodeRun && (
          <section className="mt-10">
            <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
              <div>
                <h3 className="text-lg font-semibold text-slate-100">
                  {codeRun ? "Latest executable results" : "Selected historical results"}
                </h3>

                <p className="mt-1 text-xs text-slate-500">
                  {displayedCodeResults.length} detailed evaluation results
                </p>
              </div>

              <span className="rounded-full border border-cyan-400/20 bg-cyan-400/5 px-3 py-1.5 text-xs text-cyan-300">
                {displayedPassRate.toFixed(2)}% pass rate
              </span>
            </div>

            <div className="space-y-4">
              {displayedCodeResults.map((result) => (
                <CodeEvaluationCard
                  key={`${result.case_id}-${result.id ?? ""}`}
                  result={result}
                />
              ))}
            </div>
          </section>
        )}

        <section className="mt-10">
          <div className="mb-5">
            <h3 className="text-lg font-semibold text-slate-100">
              Behavior-marker evaluation history
            </h3>

            <p className="mt-1 text-xs text-slate-500">
              Persisted agent evaluation results
            </p>
          </div>

          {isLoading ? (
            <div className="rounded-2xl border border-white/10 bg-[#0b0f18] p-8 text-center text-sm text-slate-500">
              Loading evaluation history...
            </div>
          ) : results.length === 0 ? (
            <EmptyState message="Run a Coding Agent evaluation to generate behavior-marker results." />
          ) : (
            <div className="space-y-4">
              {results.map((result, index) => (
                <EvaluationCard
                  key={
                    result.id ??
                    `${result.case_id}-${result.created_at ?? index}`
                  }
                  result={result}
                />
              ))}
            </div>
          )}
        </section>

        <section className="mt-8 rounded-xl border border-white/10 bg-white/[0.02] p-5">
          <div className="flex items-start gap-3">
            <span className="text-lg text-cyan-400">ⓘ</span>

            <div>
              <h3 className="text-sm font-medium text-slate-200">
                About the evaluation methodology
              </h3>

              <div className="mt-3 space-y-3 text-xs leading-6 text-slate-500">
                <p>
                  <strong className="text-slate-300">
                    Behavior-marker evaluation:
                  </strong>{" "}
                  Uses case-insensitive matching against predefined
                  expected behaviors. An evaluation passes at 80% or
                  higher. This is a baseline quality check, not a
                  semantic assessment of code correctness.
                </p>

                <p>
                  <strong className="text-slate-300">
                    Executable code evaluation:
                  </strong>{" "}
                  The Coding Agent generates Python code, the Testing
                  Agent independently generates pytest tests, and Docker
                  executes those tests in an isolated container.
                </p>

                <p>
                  <strong className="text-slate-300">
                    Persistent evaluation history:
                  </strong>{" "}
                  Evaluation run metadata and individual generated
                  solutions, tests and execution results are stored in
                  SQLite. Historical runs can be retrieved and inspected.
                </p>

                <p>
                  <strong className="text-slate-300">
                    Important limitation:
                  </strong>{" "}
                  AI-generated tests may overlook defects or incorrect
                  assumptions. A passing result means the generated code
                  passed the generated tests, not that the implementation
                  is universally correct. Docker isolation is a
                  development baseline, not a production-grade sandbox.
                </p>
              </div>
            </div>
          </div>
        </section>

        <footer className="mt-10 border-t border-white/10 py-6 text-center text-xs text-slate-600">
          DevForge AI · Agent Evaluation and Quality Monitoring
        </footer>
      </div>
    </main>
  );
}
