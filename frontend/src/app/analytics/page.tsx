
"use client";

import { useEffect, useState } from "react";

const API_URL =
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

type WorkflowAnalytics = {
  total: number;
  successful: number;
  failed: number;
  success_rate: number;
  average_duration_seconds: number;
  total_retries: number;
  average_retries: number;
};

type AgentAnalytics = {
  agent: string;
  total_executions: number;
  successful_executions: number;
  failed_executions: number;
  average_duration_seconds: number;
  success_rate: number;
};

type TestAnalytics = {
  total_attempts: number;
  successful_attempts: number;
  failed_attempts: number;
  timed_out_attempts: number;
  pass_rate: number;
};

type AnalyticsResponse = {
  workflows: WorkflowAnalytics;
  agents: AgentAnalytics[];
  tests: TestAnalytics;
};

export default function AnalyticsPage() {
  const [analytics, setAnalytics] =
    useState<AnalyticsResponse | null>(null);

  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState("");

  async function loadAnalytics() {
    try {
      setIsLoading(true);
      setError("");

      const response = await fetch(
        `${API_URL}/api/executions/analytics`
      );

      if (!response.ok) {
        throw new Error("Could not load execution analytics.");
      }

      const data: AnalyticsResponse = await response.json();

      setAnalytics(data);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "An unexpected error occurred."
      );
    } finally {
      setIsLoading(false);
    }
  }

  useEffect(() => {
    loadAnalytics();
  }, []);

  const workflows = analytics?.workflows;
  const tests = analytics?.tests;
  const agents = analytics?.agents ?? [];

  const slowestAgent = [...agents].sort(
    (a, b) =>
      b.average_duration_seconds - a.average_duration_seconds
  )[0];

  return (
    <main className="min-h-screen bg-[#080b12] text-slate-100">
      <header className="flex flex-wrap items-center justify-between gap-4 border-b border-white/10 bg-[#0b0f18] px-6 py-5 md:px-10">
        <div>
          <a
            href="/"
            className="text-sm font-semibold tracking-wide text-cyan-300"
          >
            DevForge AI
          </a>

          <p className="mt-1 text-xs text-slate-500">
            Software Engineering Agent
          </p>
        </div>

        <nav className="flex flex-wrap items-center gap-4 text-sm">
          <a
            href="/"
            className="rounded-lg border border-cyan-400/20 bg-cyan-400/10 px-3 py-2 text-xs font-semibold text-cyan-300 transition hover:bg-cyan-400/20"
          >
            &larr; Back to Home
          </a>

          <a href="/history" className="text-slate-400 hover:text-cyan-300">
            Workflow History
          </a>

          <span className="text-cyan-300">
            Analytics
          </span>
        </nav>
      </header>

      <section className="mx-auto max-w-7xl px-5 py-10 md:px-10">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <p className="text-xs font-semibold uppercase tracking-[0.2em] text-cyan-400">
              Execution observability
            </p>

            <h1 className="mt-3 text-3xl font-semibold tracking-tight md:text-4xl">
              Performance Analytics
            </h1>

            <p className="mt-2 text-sm text-slate-400">
              Measure agent performance, workflow reliability and execution efficiency.
            </p>
          </div>

          <button
            onClick={loadAnalytics}
            disabled={isLoading}
            className="rounded-xl border border-cyan-400/30 bg-cyan-400/10 px-4 py-2.5 text-sm font-medium text-cyan-300 transition hover:bg-cyan-400/20 disabled:opacity-50"
          >
            {isLoading ? "Refreshing..." : "Refresh analytics"}
          </button>
        </div>

        {error && (
          <div className="mt-8 rounded-xl border border-red-400/20 bg-red-400/5 p-4">
            <p className="text-sm text-red-300">{error}</p>
            <p className="mt-2 text-xs text-slate-500">
              Check that your FastAPI backend is running.
            </p>
          </div>
        )}

        {isLoading && !analytics ? (
          <div className="mt-10 rounded-2xl border border-white/10 bg-[#0b0f18] p-12 text-center text-sm text-slate-500">
            Loading performance analytics...
          </div>
        ) : analytics ? (
          <>
            <div className="mt-10 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
              <MetricCard
                label="Total workflows"
                value={workflows!.total.toString()}
                description="All recorded workflows"
              />

              <MetricCard
                label="Workflow success rate"
                value={`${workflows!.success_rate}%`}
                description={`${workflows!.successful} successful workflows`}
              />

              <MetricCard
                label="Average duration"
                value={`${workflows!.average_duration_seconds.toFixed(2)}s`}
                description="Per workflow"
              />

              <MetricCard
                label="Total retries"
                value={workflows!.total_retries.toString()}
                description={`${workflows!.average_retries.toFixed(2)} average per workflow`}
              />
            </div>

            <div className="mt-8 grid gap-6 lg:grid-cols-2">
              <section className="rounded-2xl border border-white/10 bg-[#0b0f18] p-6">
                <h2 className="font-semibold">
                  Agent execution performance
                </h2>

                <p className="mt-1 text-xs text-slate-500">
                  Average execution time per agent.
                </p>

                {agents.length === 0 ? (
                  <EmptyState message="No agent executions recorded yet." />
                ) : (
                  <div className="mt-8 space-y-6">
                    {agents.map((agent) => {
                      const maximum = Math.max(
                        ...agents.map(
                          (item) => item.average_duration_seconds
                        ),
                        1
                      );

                      const width =
                        (agent.average_duration_seconds / maximum) * 100;

                      return (
                        <div key={agent.agent}>
                          <div className="mb-2 flex justify-between gap-4 text-sm">
                            <span className="capitalize text-slate-300">
                              {agent.agent.replaceAll("_", " ")}
                            </span>

                            <span className="font-mono text-cyan-300">
                              {agent.average_duration_seconds.toFixed(2)}s
                            </span>
                          </div>

                          <div className="h-3 overflow-hidden rounded-full bg-white/5">
                            <div
                              className="h-full rounded-full bg-gradient-to-r from-cyan-500 to-blue-500 transition-all"
                              style={{ width: `${width}%` }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </section>

              <section className="rounded-2xl border border-white/10 bg-[#0b0f18] p-6">
                <h2 className="font-semibold">
                  Agent reliability
                </h2>

                <p className="mt-1 text-xs text-slate-500">
                  Successful versus failed agent executions.
                </p>

                {agents.length === 0 ? (
                  <EmptyState message="No agent executions recorded yet." />
                ) : (
                  <div className="mt-6 space-y-5">
                    {agents.map((agent) => (
                      <div key={agent.agent}>
                        <div className="mb-2 flex justify-between text-sm">
                          <span className="capitalize text-slate-300">
                            {agent.agent.replaceAll("_", " ")}
                          </span>

                          <span className="text-emerald-300">
                            {agent.success_rate}%
                          </span>
                        </div>

                        <div className="h-2 overflow-hidden rounded-full bg-white/5">
                          <div
                            className="h-full rounded-full bg-emerald-400"
                            style={{
                              width: `${agent.success_rate}%`,
                            }}
                          />
                        </div>

                        <p className="mt-2 text-[11px] text-slate-500">
                          {agent.successful_executions} successful ·{" "}
                          {agent.failed_executions} failed ·{" "}
                          {agent.total_executions} total
                        </p>
                      </div>
                    ))}
                  </div>
                )}
              </section>
            </div>

            <div className="mt-8 grid gap-6 lg:grid-cols-2">
              <section className="rounded-2xl border border-white/10 bg-[#0b0f18] p-6">
                <h2 className="font-semibold">
                  Docker testing reliability
                </h2>

                <p className="mt-1 text-xs text-slate-500">
                  Test execution results from the isolated Docker runner.
                </p>

                <div className="mt-7 grid grid-cols-2 gap-4">
                  <TestMetric
                    label="Total attempts"
                    value={tests!.total_attempts}
                  />

                  <TestMetric
                    label="Pass rate"
                    value={`${tests!.pass_rate}%`}
                  />

                  <TestMetric
                    label="Successful"
                    value={tests!.successful_attempts}
                  />

                  <TestMetric
                    label="Failed"
                    value={tests!.failed_attempts}
                  />

                  <TestMetric
                    label="Timed out"
                    value={tests!.timed_out_attempts}
                  />
                </div>
              </section>

              <section className="rounded-2xl border border-white/10 bg-[#0b0f18] p-6">
                <h2 className="font-semibold">
                  Performance insights
                </h2>

                <p className="mt-1 text-xs text-slate-500">
                  Observations based on recorded execution data.
                </p>

                <div className="mt-7 space-y-4">
                  <Insight
                    label="Slowest agent"
                    value={
                      slowestAgent
                        ? slowestAgent.agent.replaceAll("_", " ")
                        : "No data"
                    }
                    description={
                      slowestAgent
                        ? `${slowestAgent.average_duration_seconds.toFixed(2)} seconds average execution time`
                        : "No agent executions recorded."
                    }
                  />

                  <Insight
                    label="Failed workflows"
                    value={workflows!.failed.toString()}
                    description="Workflows that did not complete successfully."
                  />

                  <Insight
                    label="Average retries"
                    value={workflows!.average_retries.toFixed(2)}
                    description="Average number of retries per workflow."
                  />

                  <Insight
                    label="Test timeouts"
                    value={tests!.timed_out_attempts.toString()}
                    description="Docker test attempts that exceeded their timeout."
                  />
                </div>
              </section>
            </div>

            <p className="mt-8 text-center text-[11px] text-slate-600">
              Analytics calculated from all persisted execution records.
            </p>
          </>
        ) : null}
      </section>
    </main>
  );
}

function MetricCard({
  label,
  value,
  description,
}: {
  label: string;
  value: string;
  description: string;
}) {
  return (
    <div className="rounded-2xl border border-white/10 bg-[#0b0f18] p-5">
      <p className="text-xs text-slate-500">{label}</p>
      <p className="mt-3 text-3xl font-semibold tracking-tight text-cyan-300">
        {value}
      </p>
      <p className="mt-2 text-[11px] text-slate-600">{description}</p>
    </div>
  );
}

function TestMetric({
  label,
  value,
}: {
  label: string;
  value: string | number;
}) {
  return (
    <div className="rounded-xl border border-white/5 bg-white/[0.02] p-4">
      <p className="text-xs text-slate-500">{label}</p>
      <p className="mt-2 text-xl font-semibold text-cyan-300">
        {value}
      </p>
    </div>
  );
}

function Insight({
  label,
  value,
  description,
}: {
  label: string;
  value: string;
  description: string;
}) {
  return (
    <div className="border-b border-white/5 pb-4 last:border-0">
      <p className="text-[11px] uppercase tracking-wider text-slate-500">
        {label}
      </p>

      <p className="mt-1 text-lg font-semibold capitalize text-cyan-300">
        {value}
      </p>

      <p className="mt-1 text-xs text-slate-500">
        {description}
      </p>
    </div>
  );
}

function EmptyState({ message }: { message: string }) {
  return (
    <p className="py-10 text-center text-sm text-slate-500">
      {message}
    </p>
  );
}
