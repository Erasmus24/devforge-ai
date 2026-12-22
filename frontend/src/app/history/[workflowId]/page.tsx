
"use client";

import { Suspense, useEffect, useState } from "react";
import { useParams } from "next/navigation";

const API_URL =
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

type AgentExecution = {
  id: number;
  workflow_id: string;
  execution_id: string;
  agent: string;
  status: string;
  duration_seconds: number;
  started_at: string;
  completed_at: string;
  error: string | null;
};

type TestExecution = {
  id: number;
  workflow_id: string;
  attempt: number;
  success: number;
  exit_code: number;
  timed_out: number;
  output: string;
};

type WorkflowDetail = {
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
  agent_executions: AgentExecution[];
  test_executions: TestExecution[];
};

function WorkflowDetailContent() {
  const params = useParams<{ workflowId: string }>();
  const workflowId = params.workflowId;

  const [workflow, setWorkflow] =
    useState<WorkflowDetail | null>(null);

  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    async function loadWorkflow() {
      try {
        setIsLoading(true);
        setError("");

        const response = await fetch(
          `${API_URL}/api/executions/${workflowId}`
        );

        if (!response.ok) {
          throw new Error("Could not retrieve workflow details.");
        }

        const data: WorkflowDetail = await response.json();
        setWorkflow(data);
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

    if (workflowId) {
      loadWorkflow();
    }
  }, [workflowId]);

  if (isLoading) {
    return (
      <main className="flex min-h-screen items-center justify-center bg-[#080b12] text-slate-400">
        Loading workflow execution...
      </main>
    );
  }

  if (error || !workflow) {
    return (
      <main className="min-h-screen bg-[#080b12] p-8 text-slate-100">
        <p className="text-red-300">
          {error || "Workflow not found."}
        </p>

        <a
          href="/history"
          className="mt-4 inline-block text-sm text-cyan-300 hover:underline"
        >
          Back to workflow history
        </a>
      </main>
    );
  }

  return (
    <main className="min-h-screen bg-[#080b12] text-slate-100">
      <header className="flex flex-wrap items-center justify-between gap-4 border-b border-white/10 bg-[#0b0f18] px-6 py-5 md:px-10">
        <div>
          <a
            href="/"
            className="text-sm font-semibold text-cyan-300"
          >
            DevForge AI
          </a>

          <p className="mt-1 text-xs text-slate-500">
            Workflow Observability
          </p>
        </div>

        <nav className="flex gap-5 text-sm">
          <a
            href="/"
            className="rounded-lg border border-cyan-400/20 bg-cyan-400/10 px-3 py-2 text-xs font-semibold text-cyan-300 transition hover:bg-cyan-400/20"
          >
            &larr; Back to Home
          </a>

          <a
            href="/history"
            className="text-cyan-300"
          >
            Workflow History
          </a>
        </nav>
      </header>

      <section className="mx-auto max-w-6xl px-5 py-10 md:px-10">
        <a
          href="/history"
          className="text-xs text-cyan-400 hover:text-cyan-200"
        >
          ← Back to workflow history
        </a>

        <div className="mt-6 flex flex-wrap items-start justify-between gap-4">
          <div>
            <p className="text-xs font-semibold uppercase tracking-[0.2em] text-cyan-400">
              Execution details
            </p>

            <h1 className="mt-3 text-3xl font-semibold">
              Workflow execution
            </h1>

            <p className="mt-2 break-all font-mono text-xs text-slate-500">
              {workflow.id}
            </p>
          </div>

          <StatusBadge status={workflow.status} />
        </div>

        <section className="mt-8 rounded-2xl border border-white/10 bg-[#0b0f18] p-6">
          <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
            Original request
          </p>

          <p className="mt-3 text-sm leading-7 text-slate-200">
            {workflow.user_request}
          </p>

          <p className="mt-4 text-xs text-slate-500">
            Created: {new Date(workflow.created_at).toLocaleString()}
          </p>
        </section>

        <div className="mt-6 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <MetricCard
            label="Total duration"
            value={`${workflow.total_duration_seconds.toFixed(2)}s`}
          />

          <MetricCard
            label="Agent executions"
            value={workflow.total_agent_executions.toString()}
          />

          <MetricCard
            label="Successful agents"
            value={workflow.successful_agent_executions.toString()}
          />

          <MetricCard
            label="Retries"
            value={workflow.retry_count.toString()}
          />
        </div>

        <section className="mt-10">
          <SectionHeading
            title="Agent execution timeline"
            description="Individual agent execution records and performance."
          />

          <div className="mt-5 space-y-3">
            {workflow.agent_executions.map((execution, index) => (
              <article
                key={execution.id}
                className="relative rounded-xl border border-white/10 bg-[#0b0f18] p-5"
              >
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="flex items-center gap-3">
                    <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-cyan-400/10 text-sm font-semibold text-cyan-300">
                      {index + 1}
                    </span>

                    <div>
                      <h3 className="text-sm font-semibold capitalize text-slate-200">
                        {execution.agent.replaceAll("_", " ")} Agent
                      </h3>

                      <p className="mt-1 text-[10px] text-slate-500">
                        {execution.execution_id}
                      </p>
                    </div>
                  </div>

                  <StatusBadge status={execution.status} />
                </div>

                <div className="mt-5 grid gap-4 sm:grid-cols-3">
                  <WorkflowMetric
                    label="Duration"
                    value={`${execution.duration_seconds.toFixed(2)}s`}
                  />

                  <WorkflowMetric
                    label="Started"
                    value={new Date(execution.started_at).toLocaleTimeString()}
                  />

                  <WorkflowMetric
                    label="Completed"
                    value={new Date(execution.completed_at).toLocaleTimeString()}
                  />
                </div>

                {execution.error && (
                  <div className="mt-4 rounded-lg border border-red-400/20 bg-red-400/5 p-3 text-xs text-red-300">
                    {execution.error}
                  </div>
                )}
              </article>
            ))}
          </div>
        </section>

        <section className="mt-10">
          <SectionHeading
            title="Docker test executions"
            description="Test attempts, exit codes and captured execution output."
          />

          <div className="mt-5 space-y-4">
            {workflow.test_executions.length === 0 ? (
              <div className="rounded-xl border border-white/10 bg-[#0b0f18] p-6 text-sm text-slate-500">
                No Docker test execution records found.
              </div>
            ) : (
              workflow.test_executions.map((test) => (
                <article
                  key={test.id}
                  className="overflow-hidden rounded-xl border border-white/10 bg-[#0b0f18]"
                >
                  <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/10 p-5">
                    <div>
                      <h3 className="text-sm font-semibold text-slate-200">
                        Test attempt {test.attempt}
                      </h3>

                      <p className="mt-1 text-xs text-slate-500">
                        Exit code: {test.exit_code} · Timed out:{" "}
                        {test.timed_out ? "Yes" : "No"}
                      </p>
                    </div>

                    <StatusBadge
                      status={test.success ? "passed" : "failed"}
                    />
                  </div>

                  <div className="p-5">
                    <p className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-500">
                      Execution output
                    </p>

                    <pre className="overflow-x-auto whitespace-pre-wrap rounded-lg border border-white/5 bg-[#080b12] p-4 font-mono text-xs leading-6 text-emerald-300">
                      {test.output || "No output captured."}
                    </pre>
                  </div>
                </article>
              ))
            )}
          </div>
        </section>

        <section className="mt-10 rounded-2xl border border-white/10 bg-[#0b0f18] p-6">
          <SectionHeading
            title="Workflow summary"
            description="Final execution and testing results."
          />

          <div className="mt-5 grid gap-5 sm:grid-cols-2">
            <WorkflowMetric
              label="Workflow status"
              value={workflow.status}
            />

            <WorkflowMetric
              label="Final Docker test status"
              value={workflow.final_test_status}
            />

            <WorkflowMetric
              label="Failed agent executions"
              value={workflow.failed_agent_executions.toString()}
            />

            <WorkflowMetric
              label="Recorded retries"
              value={workflow.retry_count.toString()}
            />
          </div>
        </section>
      </section>
    </main>
  );
}

function SectionHeading({
  title,
  description,
}: {
  title: string;
  description: string;
}) {
  return (
    <div>
      <h2 className="text-lg font-semibold">{title}</h2>
      <p className="mt-1 text-xs text-slate-500">{description}</p>
    </div>
  );
}

function MetricCard({
  label,
  value,
}: {
  label: string;
  value: string;
}) {
  return (
    <div className="rounded-xl border border-white/10 bg-[#0b0f18] p-5">
      <p className="text-xs text-slate-500">{label}</p>
      <p className="mt-3 text-2xl font-semibold text-cyan-300">
        {value}
      </p>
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
      <p className="mt-1 break-words text-sm font-medium capitalize text-slate-300">
        {value}
      </p>
    </div>
  );
}

function StatusBadge({ status }: { status: string }) {
  const successful = ["success", "passed"].includes(status);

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

export default function WorkflowDetailPage() {
  return (
    <Suspense
      fallback={
        <main className="flex min-h-screen items-center justify-center bg-[#080b12] text-slate-400">
          Loading workflow execution...
        </main>
      }
    >
      <WorkflowDetailContent />
    </Suspense>
  );
}