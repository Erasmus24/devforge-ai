
"use client";

import { useEffect, useState } from "react";

const API_URL =
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

type Workflow = {
  id: string;
  user_request: string;
  status: string;
  total_agent_executions: number;
  successful_agent_executions: number;
  failed_agent_executions: number;
  total_duration_seconds: number;
  retry_count: number;
  final_test_status: string;
  created_at: string;
};

type HistoryResponse = {
  total_returned: number;
  limit: number;
  offset: number;
  executions: Workflow[];
};

export default function HistoryPage() {
  const [workflows, setWorkflows] = useState<Workflow[]>([]);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState("");

  async function loadHistory() {
    try {
      setIsLoading(true);
      setError("");

      const response = await fetch(`${API_URL}/api/executions/`);

      if (!response.ok) {
        throw new Error("Could not load workflow history.");
      }

      const data: HistoryResponse = await response.json();
      setWorkflows(data.executions);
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
    loadHistory();
  }, []);

  const totalWorkflows = workflows.length;

  const successfulWorkflows = workflows.filter(
    (workflow) => workflow.status === "success"
  ).length;

  const successRate =
    totalWorkflows > 0
      ? Math.round((successfulWorkflows / totalWorkflows) * 100)
      : 0;

  const totalAgentExecutions = workflows.reduce(
    (total, workflow) =>
      total + workflow.total_agent_executions,
    0
  );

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

        <nav className="flex items-center gap-4 text-sm">
          <a
            href="/"
            className="rounded-lg border border-cyan-400/20 bg-cyan-400/10 px-3 py-2 text-xs font-semibold text-cyan-300 transition hover:bg-cyan-400/20"
          >
            &larr; Back to Home
          </a>

          <span className="text-cyan-300">
            Workflow History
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
              Workflow History
            </h1>

            <p className="mt-2 text-sm text-slate-400">
              Monitor your AI agents, workflow executions and test results.
            </p>
          </div>

          <button
            onClick={loadHistory}
            disabled={isLoading}
            className="rounded-xl border border-cyan-400/30 bg-cyan-400/10 px-4 py-2.5 text-sm font-medium text-cyan-300 transition hover:bg-cyan-400/20 disabled:opacity-50"
          >
            {isLoading ? "Refreshing..." : "Refresh history"}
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

        <div className="mt-10 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <MetricCard
            label="Total workflows"
            value={totalWorkflows.toString()}
            description="Recorded executions"
          />

          <MetricCard
            label="Success rate"
            value={`${successRate}%`}
            description="Successful workflows"
          />

          <MetricCard
            label="Agent executions"
            value={totalAgentExecutions.toString()}
            description="Across recorded workflows"
          />

          <MetricCard
            label="Successful workflows"
            value={successfulWorkflows.toString()}
            description="Completed with passing tests"
          />
        </div>

        <section className="mt-10 overflow-hidden rounded-2xl border border-white/10 bg-[#0b0f18]">
          <div className="border-b border-white/10 px-6 py-5">
            <h2 className="font-semibold">Recent executions</h2>
            <p className="mt-1 text-xs text-slate-500">
              Workflow records retrieved from the backend database.
            </p>
          </div>

          {isLoading ? (
            <div className="p-10 text-center text-sm text-slate-500">
              Loading workflow history...
            </div>
          ) : workflows.length === 0 ? (
            <div className="p-10 text-center">
              <p className="text-sm text-slate-300">
                No workflow executions found.
              </p>
              <p className="mt-2 text-xs text-slate-500">
                Run a coding workflow to start building your history.
              </p>
            </div>
          ) : (
            <div className="divide-y divide-white/5">
              {workflows.map((workflow) => (
                    <a
                        href={`/history/${workflow.id}`}
                        key={workflow.id}
                        className="block cursor-pointer p-5 transition hover:bg-cyan-400/[0.03] md:p-6"
                    >
                  <div className="flex flex-wrap items-start justify-between gap-4">
                    <div className="min-w-0 flex-1">
                      <p className="text-sm font-medium leading-6 text-slate-200">
                        {workflow.user_request}
                      </p>

                      <p className="mt-2 break-all font-mono text-[10px] text-slate-600">
                        ID: {workflow.id}
                      </p>
                    </div>

                    <StatusBadge status={workflow.status} />
                  </div>

                  <div className="mt-5 grid grid-cols-2 gap-4 sm:grid-cols-4">
                    <WorkflowMetric
                      label="Agent executions"
                      value={workflow.total_agent_executions.toString()}
                    />

                    <WorkflowMetric
                      label="Duration"
                      value={`${workflow.total_duration_seconds.toFixed(2)}s`}
                    />

                    <WorkflowMetric
                      label="Retries"
                      value={workflow.retry_count.toString()}
                    />

                    <WorkflowMetric
                      label="Docker tests"
                      value={workflow.final_test_status}
                    />
                  </div>

                  <p className="mt-5 text-[11px] text-slate-600">
                    {new Date(workflow.created_at).toLocaleString()}
                  </p>
                </a>
              ))}
            </div>
          )}
        </section>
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

function WorkflowMetric({
  label,
  value,
}: {
  label: string;
  value: string;
}) {
  return (
    <div>
      <p className="text-[10px] uppercase tracking-wider text-slate-600">
        {label}
      </p>
      <p className="mt-1 text-sm font-medium text-slate-300">
        {value}
      </p>
    </div>
  );
}

function StatusBadge({ status }: { status: string }) {
  const successful = status === "success";

  return (
    <span
      className={`rounded-full border px-3 py-1 text-[10px] font-semibold uppercase tracking-wider ${
        successful
          ? "border-emerald-400/20 bg-emerald-400/10 text-emerald-300"
          : "border-red-400/20 bg-red-400/10 text-red-300"
      }`}
    >
      {status}
    </span>
  );
}
