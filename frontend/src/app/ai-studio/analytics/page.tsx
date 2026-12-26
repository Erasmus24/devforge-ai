"use client";

import { useCallback, useEffect, useState } from "react";
import Link from "next/link";

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";
const PAGE_SIZE = 20;

type UsageSummary = {
  total_generations: number;
  successful_generations: number;
  failed_generations: number;
  fallback_attempted_generations: number;
  fallback_recovered_generations: number;
  total_attempts: number;
  successful_attempts: number;
  failed_attempts: number;
  timeout_attempts: number;
  input_tokens: number | null;
  output_tokens: number | null;
  total_tokens: number | null;
  average_duration_ms: number | null;
  estimated_cost_usd: number | null;
  priced_attempts: number;
};

type UsageModel = {
  model_id: string;
  provider: string;
  total_attempts: number;
  total_generations: number;
  successful_attempts: number;
  failed_attempts: number;
  timeout_attempts: number;
  input_tokens: number | null;
  output_tokens: number | null;
  total_tokens: number | null;
  average_duration_ms: number | null;
  estimated_cost_usd: number | null;
  priced_attempts: number;
};

type DailyUsage = {
  usage_date: string;
  total_attempts: number;
  total_generations: number;
  successful_attempts: number;
  failed_attempts: number;
  timeout_attempts: number;
  input_tokens: number | null;
  output_tokens: number | null;
  total_tokens: number | null;
  estimated_cost_usd: number | null;
  priced_attempts: number;
};

type UsageAttempt = {
  id: number;
  generation_id: string;
  conversation_id: string | null;
  model_id: string;
  provider: string;
  strategy: string;
  attempt_number: number;
  status: string;
  input_tokens: number | null;
  output_tokens: number | null;
  total_tokens: number | null;
  duration_ms: number | null;
  estimated_cost_usd: number | null;
  error_category: string | null;
  created_at: string;
};

type UsageHistory = {
  attempts: UsageAttempt[];
  total: number;
  limit: number;
  offset: number;
};
type ProviderPerformance = {
  provider: string;
  total_attempts: number;
  total_generations: number;
  successful_attempts: number;
  failed_attempts: number;
  timeout_attempts: number;
  success_rate_pct: number | null;
  average_duration_ms: number | null;
  input_tokens: number | null;
  output_tokens: number | null;
  total_tokens: number | null;
  estimated_cost_usd: number | null;
  priced_attempts: number;
};

type ModelReliability = {
  usage_date: string;
  model_id: string;
  provider: string;
  total_attempts: number;
  total_generations: number;
  successful_attempts: number;
  failed_attempts: number;
  timeout_attempts: number;
  success_rate_pct: number | null;
  failure_rate_pct: number | null;
};

type FallbackTrend = {
  usage_date: string;
  total_generations: number;
  fallback_attempted_generations: number;
  fallback_recovered_generations: number;
  fallback_recovery_rate_pct: number | null;
};

type LatencyPercentileStats = {
  sample_count: number;
  p50_ms: number | null;
  p95_ms: number | null;
  p99_ms: number | null;
};

type ProviderLatencyPercentile = LatencyPercentileStats & {
  provider: string;
};

type LatencyPercentile = {
  overall: LatencyPercentileStats;
  by_provider: ProviderLatencyPercentile[];
};

async function fetchJson<T>(path: string): Promise<T> {
  const response = await fetch(`${API_URL}${path}`, { cache: "no-store" });
  const data = await response.json().catch(() => ({}));

  if (!response.ok) {
    const message =
      typeof data.detail === "string"
        ? data.detail
        : `Request failed with status ${response.status}`;
    throw new Error(message);
  }

  return data as T;
}

function formatNumber(value: number | null | undefined): string {
  if (value === null || value === undefined) return "Unavailable";
  return new Intl.NumberFormat().format(value);
}

function formatDuration(value: number | null): string {
  if (value === null) return "Unavailable";
  return value >= 1000
    ? `${(value / 1000).toFixed(2)} s`
    : `${Math.round(value)} ms`;
}

function formatCost(value: number | null): string {
  return value === null ? "Unavailable" : `$${value.toFixed(6)}`;
}

function formatDate(value: string): string {
  const date = new Date(value);
  return Number.isNaN(date.getTime())
    ? value
    : date.toLocaleString();
}

function statusStyle(status: string): string {
  if (status === "success") {
    return "border-emerald-800 bg-emerald-950/40 text-emerald-300";
  }
  if (status === "timeout") {
    return "border-amber-800 bg-amber-950/40 text-amber-300";
  }
  return "border-rose-800 bg-rose-950/40 text-rose-300";
}

function MetricCard({
  label,
  value,
  detail,
}: {
  label: string;
  value: string;
  detail: string;
}) {
  return (
    <div className="rounded-xl border border-slate-800 bg-[#0b111b] p-5">
      <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
        {label}
      </p>
      <p className="mt-3 break-words text-2xl font-bold text-slate-100">
        {value}
      </p>
      <p className="mt-2 text-xs text-slate-500">{detail}</p>
    </div>
  );
}

export default function AIStudioAnalyticsPage() {
  const [summary, setSummary] = useState<UsageSummary | null>(null);
  const [models, setModels] = useState<UsageModel[]>([]);
  const [daily, setDaily] = useState<DailyUsage[]>([]);
  const [history, setHistory] = useState<UsageHistory | null>(null);
  const [providers, setProviders] = useState<ProviderPerformance[]>([]);
  const [reliability, setReliability] = useState<ModelReliability[]>([]);
  const [fallbacks, setFallbacks] = useState<FallbackTrend[]>([]);
  const [latency, setLatency] = useState<LatencyPercentile | null>(null);
  const [offset, setOffset] = useState(0);
  const [datePreset, setDatePreset] = useState<
    "all" | "today" | "7d" | "30d" | "custom"
  >("all");
  const [customStartDate, setCustomStartDate] = useState("");
  const [customEndDate, setCustomEndDate] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [refreshing, setRefreshing] = useState(false);
  const [exportUrl, setExportUrl] = useState(
    `${API_URL}/api/ai-studio/analytics/export.csv`
  );

  const loadDashboard = useCallback(async () => {
    if (
      datePreset === "custom" &&
      customStartDate &&
      customEndDate &&
      customStartDate > customEndDate
    ) {
      setError("The start date cannot be later than the end date.");
      setLoading(false);
      setRefreshing(false);
      return;
    }

    setError("");
    setLoading(true);

    try {
      const dateParameters = new URLSearchParams();
      const today = new Date();
      const todayUtc = today.toISOString().slice(0, 10);

      if (datePreset === "today") {
        dateParameters.set("start_date", todayUtc);
        dateParameters.set("end_date", todayUtc);
      } else if (datePreset === "7d" || datePreset === "30d") {
        const days = datePreset === "7d" ? 6 : 29;
        const start = new Date(today);
        start.setUTCDate(start.getUTCDate() - days);

        dateParameters.set("start_date", start.toISOString().slice(0, 10));
        dateParameters.set("end_date", todayUtc);
      } else if (datePreset === "custom") {
        if (customStartDate) {
          dateParameters.set("start_date", customStartDate);
        }

        if (customEndDate) {
          dateParameters.set("end_date", customEndDate);
        }
      }

      const dateQuery = dateParameters.toString();
      const querySuffix = dateQuery ? `?${dateQuery}` : "";

      setExportUrl(
        `${API_URL}/api/ai-studio/analytics/export.csv${querySuffix}`
      );

      const [
        summaryData,
        modelData,
        dailyData,
        historyData,
        providerData,
        reliabilityData,
        fallbackData,
        latencyData,
      ] = await Promise.all([
        fetchJson<UsageSummary>(
          `/api/ai-studio/analytics/summary${querySuffix}`
        ),
        fetchJson<UsageModel[]>(
          `/api/ai-studio/analytics/models${querySuffix}`
        ),
        fetchJson<DailyUsage[]>(
          `/api/ai-studio/analytics/daily${querySuffix}`
        ),
        fetchJson<UsageHistory>(
          `/api/ai-studio/analytics/history?limit=${PAGE_SIZE}&offset=${offset}${dateQuery ? `&${dateQuery}` : ""}`
        ),
        fetchJson<ProviderPerformance[]>(
          `/api/ai-studio/analytics/providers${querySuffix}`
        ),
        fetchJson<ModelReliability[]>(
          `/api/ai-studio/analytics/reliability${querySuffix}`
        ),
        fetchJson<FallbackTrend[]>(
          `/api/ai-studio/analytics/fallbacks${querySuffix}`
        ),
        fetchJson<LatencyPercentile>(
          `/api/ai-studio/analytics/latency${querySuffix}`
        ),
      ]);

      setSummary(summaryData);
      setModels(modelData);
      setDaily(dailyData);
      setHistory(historyData);
      setProviders(providerData);
      setReliability(reliabilityData);
      setFallbacks(fallbackData);
      setLatency(latencyData);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Unable to load AI Studio usage analytics."
      );
    } finally {
      setLoading(false);
      setRefreshing(false);
    }
  }, [offset, datePreset, customStartDate, customEndDate]);

  useEffect(() => {
    void loadDashboard();
  }, [loadDashboard]);

  const maxDailyAttempts = Math.max(
    1,
    ...daily.map((item) => item.total_attempts)
  );

  const totalPages = history
    ? Math.max(1, Math.ceil(history.total / PAGE_SIZE))
    : 1;
  const currentPage = Math.floor(offset / PAGE_SIZE) + 1;

  const customDateRangeInvalid =
    datePreset === "custom" &&
    Boolean(customStartDate) &&
    Boolean(customEndDate) &&
    customStartDate > customEndDate;


  return (
    <main className="min-h-screen bg-[#080b12] text-slate-100">
      <header className="border-b border-slate-800 bg-[#0b111b]/95">
        <div className="mx-auto flex max-w-[1500px] flex-wrap items-center justify-between gap-4 px-5 py-4">
          <div>
            <p className="text-xs font-bold uppercase tracking-[0.2em] text-cyan-400">
              DevForge AI
            </p>
            <h1 className="mt-1 text-xl font-bold">Usage & Cost Analytics</h1>
          </div>

          <nav className="flex flex-wrap items-center gap-2 text-xs font-semibold">
            <Link
              href="/"
              className="rounded-lg border border-slate-700 px-3 py-2 text-slate-300 transition hover:border-cyan-500 hover:text-cyan-300"
            >
              Back to Home
            </Link>
            <Link
              href="/ai-studio"
              className="rounded-lg border border-slate-700 px-3 py-2 text-slate-300 transition hover:border-cyan-500 hover:text-cyan-300"
            >
              AI Studio
            </Link>
            <Link
              href="/ai-studio/prompts"
              className="rounded-lg border border-slate-700 px-3 py-2 text-slate-300 transition hover:border-cyan-500 hover:text-cyan-300"
            >
              Prompt Manager
            </Link>
            <Link
              href="/ai-studio/history"
              className="rounded-lg border border-slate-700 px-3 py-2 text-slate-300 transition hover:border-cyan-500 hover:text-cyan-300"
            >
              Conversation History
            </Link>
            <Link
              href="/ai-studio/models"
              className="rounded-lg border border-slate-700 px-3 py-2 text-slate-300 transition hover:border-cyan-500 hover:text-cyan-300"
            >
              Model Catalogue
            </Link>
          </nav>
        </div>
      </header>

      <div className="mx-auto max-w-[1500px] space-y-8 px-5 py-8">
        <section className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <p className="text-sm font-semibold text-cyan-400">
              AI STUDIO / OBSERVABILITY
            </p>
            <h2 className="mt-2 text-3xl font-bold tracking-tight">
              Usage overview
            </h2>
            <p className="mt-2 max-w-2xl text-sm text-slate-400">
              Monitor model attempts, provider-reported token consumption,
              response performance, and generation outcomes.
            </p>
          </div>

          <button
            type="button"
            onClick={() => {
              setRefreshing(true);
              void loadDashboard();
            }}
            disabled={loading || refreshing}
            className="rounded-lg border border-cyan-800 bg-cyan-950/40 px-4 py-2.5 text-sm font-semibold text-cyan-300 transition hover:border-cyan-500 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {refreshing ? "Refreshing..." : "Refresh data"}
          </button>
        </section>

        <section className="rounded-xl border border-slate-800 bg-[#0b111b] p-5">
          <div className="flex flex-wrap items-end gap-4">
            <div className="min-w-[220px] flex-1">
              <label
                htmlFor="analytics-date-preset"
                className="mb-2 block text-sm font-medium text-slate-300"
              >
                Reporting period
              </label>
              <select
                id="analytics-date-preset"
                value={datePreset}
                onChange={(event) => {
                  setDatePreset(
                    event.target.value as
                      | "all"
                      | "today"
                      | "7d"
                      | "30d"
                      | "custom"
                  );
                  setOffset(0);
                }}
                className="w-full rounded-lg border border-slate-700 bg-[#080b12] px-3 py-2.5 text-sm text-slate-200 outline-none transition focus:border-cyan-500"
              >
                <option value="all">All time</option>
                <option value="today">Today</option>
                <option value="7d">Last 7 days</option>
                <option value="30d">Last 30 days</option>
                <option value="custom">Custom date range</option>
              </select>
            </div>

            {datePreset === "custom" && (
              <>
                <div className="min-w-[180px] flex-1">
                  <label
                    htmlFor="analytics-start-date"
                    className="mb-2 block text-sm font-medium text-slate-300"
                  >
                    Start date
                  </label>
                  <input
                    id="analytics-start-date"
                    type="date"
                    value={customStartDate}
                    onChange={(event) => {
                      setCustomStartDate(event.target.value);
                      setOffset(0);
                    }}
                    className="w-full rounded-lg border border-slate-700 bg-[#080b12] px-3 py-2.5 text-sm text-slate-200 outline-none transition focus:border-cyan-500"
                  />
                </div>

                <div className="min-w-[180px] flex-1">
                  <label
                    htmlFor="analytics-end-date"
                    className="mb-2 block text-sm font-medium text-slate-300"
                  >
                    End date
                  </label>
                  <input
                    id="analytics-end-date"
                    type="date"
                    value={customEndDate}
                    onChange={(event) => {
                      setCustomEndDate(event.target.value);
                      setOffset(0);
                    }}
                    className="w-full rounded-lg border border-slate-700 bg-[#080b12] px-3 py-2.5 text-sm text-slate-200 outline-none transition focus:border-cyan-500"
                  />
                </div>
              </>
            )}

            {customDateRangeInvalid ? (
              <span
                aria-disabled="true"
                className="cursor-not-allowed rounded-lg border border-slate-700 px-4 py-2.5 text-sm font-semibold text-slate-500"
                title="Correct the custom date range before exporting."
              >
                Export CSV
              </span>
            ) : (
              <a
                href={exportUrl}
                className="rounded-lg border border-cyan-700 bg-cyan-950/40 px-4 py-2.5 text-sm font-semibold text-cyan-300 transition hover:border-cyan-500 hover:bg-cyan-900/40"
              >
                Export CSV
              </a>
            )}
          </div>

          {customDateRangeInvalid && (
            <p className="mt-3 text-sm text-rose-400" role="alert">
              The start date cannot be later than the end date.
            </p>
          )}

          <p className="mt-3 text-xs text-slate-500">
            Date filters apply consistently to usage summaries, model and provider metrics,
            reliability trends, fallback frequency, latency percentiles, and generation history. Dates use UTC.
          </p>
        </section>

        {error && (
          <div
            role="alert"
            className="rounded-xl border border-rose-800 bg-rose-950/30 p-4 text-sm text-rose-300"
          >
            <p className="font-semibold">Analytics could not be loaded</p>
            <p className="mt-1">{error}</p>
            <p className="mt-2 text-xs text-rose-400">
              Check that the DevForge backend is running and the analytics
              endpoints are available.
            </p>
          </div>
        )}

        {loading && !summary ? (
          <div className="rounded-xl border border-slate-800 bg-[#0b111b] p-10 text-center text-sm text-slate-400">
            Loading AI Studio usage data...
          </div>
        ) : (
          <>
            <section>
              <div className="mb-4 flex items-center justify-between">
                <h3 className="text-lg font-bold">Performance overview</h3>
                <span className="text-xs text-slate-500">
                  Recorded model attempts
                </span>
              </div>

              <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
                <MetricCard
                  label="Generations"
                  value={formatNumber(summary?.total_generations)}
                  detail="Distinct generation requests"
                />
                <MetricCard
                  label="Model attempts"
                  value={formatNumber(summary?.total_attempts)}
                  detail="Includes fallback model attempts"
                />
                <MetricCard
                  label="Successful attempts"
                  value={formatNumber(summary?.successful_attempts)}
                  detail={`${formatNumber(summary?.failed_attempts)} failed · ${formatNumber(summary?.timeout_attempts)} timed out`}
                />
                <MetricCard
                  label="Total tokens"
                  value={formatNumber(summary?.total_tokens)}
                  detail={`${formatNumber(summary?.input_tokens)} input · ${formatNumber(summary?.output_tokens)} output`}
                />
                <MetricCard
                  label="Average duration"
                  value={formatDuration(summary?.average_duration_ms ?? null)}
                  detail="Average recorded attempt duration"
                />
                <MetricCard
                  label="Estimated cost"
                  value={formatCost(summary?.estimated_cost_usd ?? null)}
                  detail={`${formatNumber(summary?.priced_attempts)} attempts with verified pricing`}
                />
              </div>
            </section>

            <section>
              <div className="mb-4">
                <h3 className="text-lg font-bold">
                  Generation outcomes &amp; fallback recovery
                </h3>
                <p className="mt-1 text-xs text-slate-500">
                  Generation-level results, separate from individual model attempts.
                </p>
              </div>

              <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
                <MetricCard
                  label="Successful generations"
                  value={formatNumber(summary?.successful_generations)}
                  detail="At least one model attempt succeeded"
                />
                <MetricCard
                  label="Failed generations"
                  value={formatNumber(summary?.failed_generations)}
                  detail="No model attempt succeeded"
                />
                <MetricCard
                  label="Fallback attempted"
                  value={formatNumber(summary?.fallback_attempted_generations)}
                  detail="Generations with more than one model attempt"
                />
                <MetricCard
                  label="Fallback recovered"
                  value={
                    summary && summary.fallback_attempted_generations > 0
                      ? `${formatNumber(summary.fallback_recovered_generations)} (${((summary.fallback_recovered_generations / summary.fallback_attempted_generations) * 100).toFixed(1)}%)`
                      : "N/A"
                  }
                  detail={
                    summary && summary.fallback_attempted_generations > 0
                      ? "Fallback attempts that recovered successfully"
                      : "No fallback attempts recorded"
                  }
                />
              </div>
            </section>

            <section className="space-y-6">
              <div>
                <h3 className="text-lg font-bold">Provider performance</h3>
                <p className="mt-1 text-xs text-slate-500">
                  Compare provider reliability, throughput, latency and recorded usage.
                </p>
              </div>
              <div className="overflow-x-auto rounded-xl border border-slate-800 bg-[#0b111b]">
                <table className="w-full min-w-[850px] text-left text-sm">
                  <thead className="border-b border-slate-800 text-xs uppercase tracking-wide text-slate-500">
                    <tr>
                      <th className="px-4 py-3">Provider</th>
                      <th className="px-4 py-3">Attempts</th>
                      <th className="px-4 py-3">Generations</th>
                      <th className="px-4 py-3">Success rate</th>
                      <th className="px-4 py-3">Avg latency</th>
                      <th className="px-4 py-3">Tokens</th>
                      <th className="px-4 py-3">Est. cost</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/80">
                    {providers.map((item) => (
                      <tr key={item.provider}>
                        <td className="px-4 py-3 font-semibold text-slate-200">{item.provider}</td>
                        <td className="px-4 py-3 text-slate-300">{formatNumber(item.total_attempts)}</td>
                        <td className="px-4 py-3 text-slate-300">{formatNumber(item.total_generations)}</td>
                        <td className="px-4 py-3 text-slate-300">{item.success_rate_pct === null ? "N/A" : `${item.success_rate_pct.toFixed(1)}%`}</td>
                        <td className="px-4 py-3 text-slate-300">{formatDuration(item.average_duration_ms)}</td>
                        <td className="px-4 py-3 text-slate-300">{formatNumber(item.total_tokens)}</td>
                        <td className="px-4 py-3 text-slate-300">{formatCost(item.estimated_cost_usd)}</td>
                      </tr>
                    ))}
                    {providers.length === 0 && (
                      <tr><td colSpan={7} className="px-4 py-8 text-center text-slate-500">No provider performance data for this date range.</td></tr>
                    )}
                  </tbody>
                </table>
              </div>
            </section>

            <section className="space-y-4">
              <div>
                <h3 className="text-lg font-bold">Model reliability trends</h3>
                <p className="mt-1 text-xs text-slate-500">
                  Daily outcomes grouped by model and provider. Counts represent individual attempts.
                </p>
              </div>
              <div className="overflow-x-auto rounded-xl border border-slate-800 bg-[#0b111b]">
                <table className="w-full min-w-[900px] text-left text-sm">
                  <thead className="border-b border-slate-800 text-xs uppercase tracking-wide text-slate-500">
                    <tr>
                      <th className="px-4 py-3">Date (UTC)</th>
                      <th className="px-4 py-3">Model</th>
                      <th className="px-4 py-3">Provider</th>
                      <th className="px-4 py-3">Attempts</th>
                      <th className="px-4 py-3">Success</th>
                      <th className="px-4 py-3">Failed</th>
                      <th className="px-4 py-3">Timeout</th>
                      <th className="px-4 py-3">Success rate</th>
                      <th className="px-4 py-3">Failure rate</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/80">
                    {reliability.map((item) => (
                      <tr key={`${item.usage_date}-${item.provider}-${item.model_id}`}>
                        <td className="whitespace-nowrap px-4 py-3 text-slate-400">{item.usage_date}</td>
                        <td className="px-4 py-3 font-medium text-slate-200">{item.model_id}</td>
                        <td className="px-4 py-3 text-slate-300">{item.provider}</td>
                        <td className="px-4 py-3 text-slate-300">{formatNumber(item.total_attempts)}</td>
                        <td className="px-4 py-3 text-emerald-300">{formatNumber(item.successful_attempts)}</td>
                        <td className="px-4 py-3 text-rose-300">{formatNumber(item.failed_attempts)}</td>
                        <td className="px-4 py-3 text-amber-300">{formatNumber(item.timeout_attempts)}</td>
                        <td className="px-4 py-3 text-slate-300">{item.success_rate_pct === null ? "N/A" : `${item.success_rate_pct.toFixed(1)}%`}</td>
                        <td className="px-4 py-3 text-slate-300">{item.failure_rate_pct === null ? "N/A" : `${item.failure_rate_pct.toFixed(1)}%`}</td>
                      </tr>
                    ))}
                    {reliability.length === 0 && (
                      <tr><td colSpan={9} className="px-4 py-8 text-center text-slate-500">No model reliability data for this date range.</td></tr>
                    )}
                  </tbody>
                </table>
              </div>
            </section>

            <section className="space-y-4">
              <div>
                <h3 className="text-lg font-bold">Fallback frequency over time</h3>
                <p className="mt-1 text-xs text-slate-500">
                  Each generation is counted once per day, including whether a fallback recovered successfully.
                </p>
              </div>
              <div className="overflow-x-auto rounded-xl border border-slate-800 bg-[#0b111b]">
                <table className="w-full min-w-[700px] text-left text-sm">
                  <thead className="border-b border-slate-800 text-xs uppercase tracking-wide text-slate-500">
                    <tr>
                      <th className="px-4 py-3">Date (UTC)</th>
                      <th className="px-4 py-3">Generations</th>
                      <th className="px-4 py-3">Fallback attempted</th>
                      <th className="px-4 py-3">Recovered</th>
                      <th className="px-4 py-3">Recovery rate</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/80">
                    {fallbacks.map((item) => (
                      <tr key={item.usage_date}>
                        <td className="px-4 py-3 text-slate-400">{item.usage_date}</td>
                        <td className="px-4 py-3 text-slate-300">{formatNumber(item.total_generations)}</td>
                        <td className="px-4 py-3 text-slate-300">{formatNumber(item.fallback_attempted_generations)}</td>
                        <td className="px-4 py-3 text-emerald-300">{formatNumber(item.fallback_recovered_generations)}</td>
                        <td className="px-4 py-3 text-slate-300">{item.fallback_recovery_rate_pct === null ? "N/A" : `${item.fallback_recovery_rate_pct.toFixed(1)}%`}</td>
                      </tr>
                    ))}
                    {fallbacks.length === 0 && (
                      <tr><td colSpan={5} className="px-4 py-8 text-center text-slate-500">No fallback trend data for this date range.</td></tr>
                    )}
                  </tbody>
                </table>
              </div>
            </section>

            <section className="space-y-4">
              <div>
                <h3 className="text-lg font-bold">Latency percentiles</h3>
                <p className="mt-1 text-xs text-slate-500">
                  P50, P95 and P99 are calculated from individual recorded attempt durations, including failed and timed-out attempts.
                </p>
              </div>
              <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
                <MetricCard label="Latency samples" value={formatNumber(latency?.overall.sample_count)} detail="Attempts with a recorded duration" />
                <MetricCard label="P50 latency" value={formatDuration(latency?.overall.p50_ms ?? null)} detail="Median attempt duration" />
                <MetricCard label="P95 latency" value={formatDuration(latency?.overall.p95_ms ?? null)} detail="95th percentile attempt duration" />
                <MetricCard label="P99 latency" value={formatDuration(latency?.overall.p99_ms ?? null)} detail="99th percentile attempt duration" />
              </div>
              <div className="overflow-x-auto rounded-xl border border-slate-800 bg-[#0b111b]">
                <table className="w-full min-w-[650px] text-left text-sm">
                  <thead className="border-b border-slate-800 text-xs uppercase tracking-wide text-slate-500">
                    <tr>
                      <th className="px-4 py-3">Provider</th>
                      <th className="px-4 py-3">Samples</th>
                      <th className="px-4 py-3">P50</th>
                      <th className="px-4 py-3">P95</th>
                      <th className="px-4 py-3">P99</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/80">
                    {latency?.by_provider.map((item) => (
                      <tr key={item.provider}>
                        <td className="px-4 py-3 font-semibold text-slate-200">{item.provider}</td>
                        <td className="px-4 py-3 text-slate-300">{formatNumber(item.sample_count)}</td>
                        <td className="px-4 py-3 text-slate-300">{formatDuration(item.p50_ms)}</td>
                        <td className="px-4 py-3 text-slate-300">{formatDuration(item.p95_ms)}</td>
                        <td className="px-4 py-3 text-slate-300">{formatDuration(item.p99_ms)}</td>
                      </tr>
                    ))}
                    {(!latency || latency.by_provider.length === 0) && (
                      <tr><td colSpan={5} className="px-4 py-8 text-center text-slate-500">No provider latency samples for this date range.</td></tr>
                    )}
                  </tbody>
                </table>
              </div>
            </section>
            <section className="grid gap-6 xl:grid-cols-[1.5fr_1fr]">
              <div className="rounded-xl border border-slate-800 bg-[#0b111b] p-5">
                <div className="mb-5">
                  <h3 className="text-lg font-bold">Daily usage trend</h3>
                  <p className="mt-1 text-xs text-slate-500">
                    Recorded attempts by date, grouped by outcome
                  </p>
                </div>

                {daily.length === 0 ? (
                  <p className="py-10 text-center text-sm text-slate-500">
                    No daily usage data recorded yet.
                  </p>
                ) : (
                  <div className="space-y-4">
                    {daily.map((item) => {
                      const successWidth =
                        (item.successful_attempts / maxDailyAttempts) * 100;
                      const failedWidth =
                        (item.failed_attempts / maxDailyAttempts) * 100;
                      const timeoutWidth =
                        (item.timeout_attempts / maxDailyAttempts) * 100;

                      return (
                        <div key={item.usage_date}>
                          <div className="mb-2 flex items-center justify-between gap-3 text-xs">
                            <span className="font-semibold text-slate-300">
                              {item.usage_date}
                            </span>
                            <span className="text-slate-500">
                              {formatNumber(item.total_attempts)} attempts
                            </span>
                          </div>
                          <div className="flex h-3 w-full overflow-hidden rounded-full bg-slate-800">
                            <div
                              className="bg-emerald-500"
                              style={{ width: `${successWidth}%` }}
                              title={`${item.successful_attempts} successful`}
                            />
                            <div
                              className="bg-rose-500"
                              style={{ width: `${failedWidth}%` }}
                              title={`${item.failed_attempts} failed`}
                            />
                            <div
                              className="bg-amber-400"
                              style={{ width: `${timeoutWidth}%` }}
                              title={`${item.timeout_attempts} timed out`}
                            />
                          </div>
                          <p className="mt-1 text-[11px] text-slate-500">
                            {formatNumber(item.total_tokens)} tokens ·{" "}
                            {formatNumber(item.total_generations)} generations
                          </p>
                        </div>
                      );
                    })}
                  </div>
                )}

                <div className="mt-5 flex flex-wrap gap-4 border-t border-slate-800 pt-4 text-xs text-slate-400">
                  <span className="flex items-center gap-2">
                    <span className="h-2.5 w-2.5 rounded-sm bg-emerald-500" />
                    Successful
                  </span>
                  <span className="flex items-center gap-2">
                    <span className="h-2.5 w-2.5 rounded-sm bg-rose-500" />
                    Failed
                  </span>
                  <span className="flex items-center gap-2">
                    <span className="h-2.5 w-2.5 rounded-sm bg-amber-400" />
                    Timeout
                  </span>
                </div>
              </div>

              <div className="rounded-xl border border-slate-800 bg-[#0b111b] p-5">
                <h3 className="text-lg font-bold">Attempt outcomes</h3>
                <p className="mt-1 text-xs text-slate-500">
                  Overall distribution across recorded model attempts
                </p>

                {summary && summary.total_attempts > 0 ? (
                  <div className="mt-6 space-y-5">
                    {[
                      {
                        label: "Successful",
                        count: summary.successful_attempts,
                        color: "bg-emerald-500",
                      },
                      {
                        label: "Failed",
                        count: summary.failed_attempts,
                        color: "bg-rose-500",
                      },
                      {
                        label: "Timeout",
                        count: summary.timeout_attempts,
                        color: "bg-amber-400",
                      },
                    ].map((item) => {
                      const percentage =
                        (item.count / summary.total_attempts) * 100;

                      return (
                        <div key={item.label}>
                          <div className="mb-2 flex justify-between text-sm">
                            <span className="text-slate-300">
                              {item.label}
                            </span>
                            <span className="text-slate-400">
                              {formatNumber(item.count)} (
                              {percentage.toFixed(1)}%)
                            </span>
                          </div>
                          <div className="h-2 overflow-hidden rounded-full bg-slate-800">
                            <div
                              className={`h-full rounded-full ${item.color}`}
                              style={{ width: `${percentage}%` }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                ) : (
                  <p className="py-10 text-center text-sm text-slate-500">
                    No attempt outcomes available yet.
                  </p>
                )}

                <div className="mt-7 rounded-lg border border-slate-800 bg-[#080d16] p-4">
                  <p className="text-xs font-semibold text-slate-400">
                    Cost tracking
                  </p>
                  <p className="mt-2 text-sm font-bold text-amber-300">
                    {summary?.estimated_cost_usd === null ||
                    summary?.estimated_cost_usd === undefined
                      ? "Pricing unavailable"
                      : formatCost(summary.estimated_cost_usd)}
                  </p>
                  <p className="mt-1 text-xs leading-relaxed text-slate-500">
                    Costs are only reported when verified model pricing is
                    configured. Unknown pricing is never treated as zero.
                  </p>
                </div>
              </div>
            </section>

            <section className="rounded-xl border border-slate-800 bg-[#0b111b] p-5">
              <div className="mb-5">
                <h3 className="text-lg font-bold">Model comparison</h3>
                <p className="mt-1 text-xs text-slate-500">
                  Usage and performance grouped by model
                </p>
              </div>

              {models.length === 0 ? (
                <p className="py-8 text-center text-sm text-slate-500">
                  No model usage has been recorded yet.
                </p>
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full min-w-[1100px] text-left text-sm">
                    <thead className="border-b border-slate-800 text-xs uppercase tracking-wider text-slate-500">
                      <tr>
                        <th className="px-3 py-3">Model</th>
                        <th className="px-3 py-3">Attempts</th>
                        <th className="px-3 py-3">Generations</th>
                        <th className="px-3 py-3">Success</th>
                        <th className="px-3 py-3">Success rate</th>
                        <th className="px-3 py-3">Failure rate</th>
                        <th className="px-3 py-3">Tokens</th>
                        <th className="px-3 py-3">Avg. duration</th>
                        <th className="px-3 py-3">Cost</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/80">
                      {models.map((model) => (
                        <tr key={model.model_id} className="hover:bg-slate-900/40">
                          <td className="px-3 py-4">
                            <p className="font-semibold text-slate-200">
                              {model.model_id}
                            </p>
                            <p className="mt-1 text-xs text-slate-500">
                              {model.provider}
                            </p>
                          </td>
                          <td className="px-3 py-4 text-slate-300">
                            {formatNumber(model.total_attempts)}
                          </td>
                          <td className="px-3 py-4 text-slate-300">
                            {formatNumber(model.total_generations)}
                          </td>
                          <td className="px-3 py-4 text-emerald-300">
                            {formatNumber(model.successful_attempts)}
                          </td>
                          <td className="px-3 py-4 text-emerald-300">
                            {model.total_attempts > 0
                              ? `${((model.successful_attempts / model.total_attempts) * 100).toFixed(1)}%`
                              : "N/A"}
                          </td>
                          <td className="px-3 py-4 text-rose-300">
                            {model.total_attempts > 0
                              ? `${(((model.failed_attempts + model.timeout_attempts) / model.total_attempts) * 100).toFixed(1)}%`
                              : "N/A"}
                          </td>
                          <td className="px-3 py-4 text-slate-300">
                            {formatNumber(model.total_tokens)}
                          </td>
                          <td className="px-3 py-4 text-slate-300">
                            {formatDuration(model.average_duration_ms)}
                          </td>
                          <td className="px-3 py-4 text-slate-300">
                            {formatCost(model.estimated_cost_usd)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </section>

            <section className="rounded-xl border border-slate-800 bg-[#0b111b] p-5">
              <div className="mb-5 flex flex-wrap items-end justify-between gap-3">
                <div>
                  <h3 className="text-lg font-bold">Generation attempt history</h3>
                  <p className="mt-1 text-xs text-slate-500">
                    Each row represents one provider/model attempt, including
                    fallback attempts.
                  </p>
                </div>
                <span className="text-xs text-slate-500">
                  {formatNumber(history?.total ?? 0)} total records
                </span>
              </div>

              {!history || history.attempts.length === 0 ? (
                <p className="py-10 text-center text-sm text-slate-500">
                  No generation attempts have been recorded yet.
                </p>
              ) : (
                <>
                  <div className="overflow-x-auto">
                    <table className="w-full min-w-[1050px] text-left text-sm">
                      <thead className="border-b border-slate-800 text-xs uppercase tracking-wider text-slate-500">
                        <tr>
                          <th className="px-3 py-3">Date</th>
                          <th className="px-3 py-3">Model</th>
                          <th className="px-3 py-3">Attempt</th>
                          <th className="px-3 py-3">Status</th>
                          <th className="px-3 py-3">Tokens</th>
                          <th className="px-3 py-3">Duration</th>
                          <th className="px-3 py-3">Strategy</th>
                          <th className="px-3 py-3">Error category</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/80">
                        {history.attempts.map((attempt) => (
                          <tr key={attempt.id} className="hover:bg-slate-900/40">
                            <td className="whitespace-nowrap px-3 py-4 text-xs text-slate-400">
                              {formatDate(attempt.created_at)}
                            </td>
                            <td className="px-3 py-4">
                              <p className="font-semibold text-slate-200">
                                {attempt.model_id}
                              </p>
                              <p className="mt-1 text-xs text-slate-500">
                                {attempt.provider}
                              </p>
                            </td>
                            <td className="px-3 py-4 text-slate-300">
                              #{attempt.attempt_number}
                            </td>
                            <td className="px-3 py-4">
                              <span
                                className={`inline-flex rounded-full border px-2.5 py-1 text-xs font-semibold ${statusStyle(attempt.status)}`}
                              >
                                {attempt.status}
                              </span>
                            </td>
                            <td className="px-3 py-4 text-slate-300">
                              {formatNumber(attempt.total_tokens)}
                            </td>
                            <td className="px-3 py-4 text-slate-300">
                              {formatDuration(attempt.duration_ms)}
                            </td>
                            <td className="px-3 py-4 text-xs text-slate-400">
                              {attempt.strategy}
                            </td>
                            <td className="px-3 py-4 text-xs text-slate-400">
                              {attempt.error_category || "—"}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>

                  <div className="mt-5 flex flex-wrap items-center justify-between gap-3 border-t border-slate-800 pt-4">
                    <p className="text-xs text-slate-500">
                      Page {currentPage} of {totalPages}
                    </p>
                    <div className="flex gap-2">
                      <button
                        type="button"
                        onClick={() =>
                          setOffset((value) => Math.max(0, value - PAGE_SIZE))
                        }
                        disabled={offset === 0 || loading}
                        className="rounded-lg border border-slate-700 px-3 py-2 text-xs font-semibold text-slate-300 transition hover:border-cyan-600 disabled:cursor-not-allowed disabled:opacity-40"
                      >
                        Previous
                      </button>
                      <button
                        type="button"
                        onClick={() => setOffset((value) => value + PAGE_SIZE)}
                        disabled={
                          loading ||
                          offset + PAGE_SIZE >= (history?.total ?? 0)
                        }
                        className="rounded-lg border border-slate-700 px-3 py-2 text-xs font-semibold text-slate-300 transition hover:border-cyan-600 disabled:cursor-not-allowed disabled:opacity-40"
                      >
                        Next
                      </button>
                    </div>
                  </div>
                </>
              )}
            </section>

            <p className="text-center text-xs text-slate-600">
              Usage figures reflect recorded provider attempts. Token values
              may be unavailable when a provider does not return usage
              metadata. Costs require verified pricing.
            </p>
          </>
        )}
      </div>
    </main>
  );
}
