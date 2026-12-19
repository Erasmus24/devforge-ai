
"use client";

import { ChangeEvent, useMemo, useState } from "react";
import Link from "next/link";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

const API_URL =
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

type ProjectTestingResponse = {
  generated_response: string;
  generated_tests: string;
  execution: {
    success: boolean;
    exit_code: number | null;
    output: string;
    timed_out: boolean;
  };
};

type ProjectFile = {
  name: string;
  content: string;
  size: number;
};

const MAX_FILES = 50;
const MAX_FILE_SIZE = 100_000;
const MAX_PROJECT_SIZE = 500_000;

export default function ProjectTestingPage() {
  const [files, setFiles] = useState<Record<string, ProjectFile>>({});
  const [objective, setObjective] = useState(
    "Generate comprehensive pytest tests covering normal cases, edge cases, boundary conditions and invalid inputs."
  );
  const [timeout, setTimeoutValue] = useState(60);

  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] =
    useState<ProjectTestingResponse | null>(null);

  const [activeTab, setActiveTab] = useState<
    "tests" | "output" | "explanation"
  >("output");

  const fileList = useMemo(
    () => Object.values(files),
    [files]
  );

  const totalSize = useMemo(
    () => fileList.reduce((total, file) => total + file.size, 0),
    [fileList]
  );

  async function handleFilesSelected(
    event: ChangeEvent<HTMLInputElement>
  ) {
    const selectedFiles = Array.from(event.target.files || []);

    setError("");
    setResult(null);

    if (selectedFiles.length === 0) return;

    const pythonFiles = selectedFiles.filter(
      (file) => file.name.toLowerCase().endsWith(".py")
    );

    if (pythonFiles.length !== selectedFiles.length) {
      setError("Only Python (.py) files are supported.");
      event.target.value = "";
      return;
    }

    if (pythonFiles.length > MAX_FILES) {
      setError(`A maximum of ${MAX_FILES} Python files is allowed.`);
      event.target.value = "";
      return;
    }

    try {
      const loadedFiles: Record<string, ProjectFile> = {};

      let combinedSize = 0;

      for (const file of pythonFiles) {
        const relativePath =
          file.webkitRelativePath || file.name;

        const normalizedPath = relativePath
          .replace(/\\/g, "/")
          .split("/")
          .filter((part) => part !== "." && part !== "")
          .join("/");

        if (
          !normalizedPath ||
          normalizedPath.startsWith("/") ||
          normalizedPath.split("/").includes("..") ||
          normalizedPath.includes(":")
        ) {
          throw new Error(
            `Invalid project file path: ${relativePath}`
          );
        }

        if (normalizedPath.toLowerCase().endsWith("/test_generated.py")) {
          throw new Error(
            "test_generated.py is reserved for generated tests."
          );
        }

        if (file.size > MAX_FILE_SIZE) {
          throw new Error(
            `${relativePath} exceeds the 100 KB file limit.`
          );
        }

        combinedSize += file.size;

        if (combinedSize > MAX_PROJECT_SIZE) {
          throw new Error(
            "The total project size cannot exceed 500 KB."
          );
        }

        if (loadedFiles[normalizedPath]) {
          throw new Error(
            `Duplicate project file: ${normalizedPath}`
          );
        }

        const content = await file.text();

        loadedFiles[normalizedPath] = {
          name: normalizedPath,
          content,
          size: file.size,
        };
      }

      setFiles(loadedFiles);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Could not read the selected project files."
      );
    } finally {
      event.target.value = "";
    }
  }

  function removeFile(filename: string) {
    setFiles((previous) => {
      const updated = { ...previous };
      delete updated[filename];
      return updated;
    });

    setResult(null);
  }

  function clearProject() {
    setFiles({});
    setResult(null);
    setError("");
  }

  async function handleExecute() {
    if (isLoading) return;

    if (fileList.length === 0) {
      setError("Select at least one Python project file.");
      return;
    }

    if (!objective.trim()) {
      setError("Enter a testing objective.");
      return;
    }

    setIsLoading(true);
    setError("");
    setResult(null);
    setActiveTab("output");

    try {
      const projectFiles = Object.fromEntries(
        fileList.map((file) => [
          file.name,
          file.content,
        ])
      );

      const response = await fetch(
        `${API_URL}/api/ai/testing/execute`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            objective: objective.trim(),
            project_files: projectFiles,
            timeout,
          }),
        }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          data.detail ||
            "Project testing could not be completed."
        );
      }

      setResult(data as ProjectTestingResponse);
      setActiveTab("output");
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

  return (
    <main className="min-h-screen bg-[#080b12] text-slate-100">

      {/* HEADER */}
      <header className="flex h-16 items-center justify-between border-b border-white/10 bg-[#0b0f18] px-5 md:px-8">
        <div className="flex items-center gap-4">
          <Link
            href="/"
            className="flex h-9 w-9 items-center justify-center rounded-lg border border-cyan-400/20 bg-cyan-400/10 text-lg text-cyan-300 transition hover:bg-cyan-400/20"
            title="Back to AI Workspace"
          >
            ←
          </Link>

          <div>
            <h1 className="text-sm font-semibold tracking-wide">
              DevForge AI
            </h1>
            <p className="text-xs text-slate-500">
              Project Testing Workspace
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2 rounded-full border border-emerald-400/20 bg-emerald-400/5 px-3 py-1.5 text-xs text-emerald-300">
          <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
          Docker Runner
        </div>
      </header>

      <div className="mx-auto max-w-7xl px-4 py-8 md:px-8">

        {/* PAGE INTRO */}
        <section className="mb-8">
          <p className="mb-3 text-xs font-semibold uppercase tracking-[0.2em] text-cyan-400">
            Automated Quality Engineering
          </p>

          <h2 className="text-3xl font-semibold tracking-tight md:text-4xl">
            Test your entire Python project.
          </h2>

          <p className="mt-3 max-w-2xl text-sm leading-7 text-slate-400">
            Upload your Python project, describe what you want
            tested, and let the Testing Agent generate and execute
            a pytest suite inside an isolated Docker runner.
          </p>
        </section>

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-[minmax(0,1fr)_360px]">

          {/* MAIN PANEL */}
          <section className="space-y-6">

            {/* PROJECT FILES */}
            <div className="rounded-2xl border border-white/10 bg-[#0b0f18] p-5 md:p-6">

              <div className="mb-5 flex items-center justify-between gap-3">
                <div>
                  <h3 className="text-sm font-semibold">
                    Python project files
                  </h3>
                  <p className="mt-1 text-xs text-slate-500">
                    Select multiple .py files or an entire folder.
                  </p>
                </div>

                <span className="rounded-lg border border-white/10 bg-white/[0.03] px-3 py-1.5 text-xs text-slate-400">
                  {fileList.length}/{MAX_FILES} files
                </span>
              </div>

              <label
                htmlFor="project-files"
                className="group flex cursor-pointer flex-col items-center justify-center rounded-xl border border-dashed border-cyan-400/30 bg-cyan-400/[0.025] px-5 py-10 text-center transition hover:border-cyan-400/60 hover:bg-cyan-400/[0.06]"
              >
                <div className="mb-4 flex h-12 w-12 items-center justify-center rounded-xl border border-cyan-400/20 bg-cyan-400/10 text-2xl text-cyan-300">
                  ↑
                </div>

                <p className="text-sm font-medium text-slate-200">
                  Choose Python project files
                </p>

                <p className="mt-2 text-xs text-slate-500">
                  Multiple files supported · Maximum 50 files
                </p>

                <span className="mt-4 rounded-lg bg-cyan-400 px-4 py-2 text-xs font-semibold text-slate-950 transition group-hover:bg-cyan-300">
                  Browse files
                </span>

                <input
                  id="project-files"
                  type="file"
                  accept=".py"
                  multiple
                  onChange={handleFilesSelected}
                  disabled={isLoading}
                  className="hidden"
                />
              </label>

              {fileList.length > 0 && (
                <div className="mt-5">

                  <div className="mb-3 flex items-center justify-between">
                    <p className="text-xs font-medium text-slate-300">
                      Loaded project files
                    </p>

                    <button
                      type="button"
                      onClick={clearProject}
                      disabled={isLoading}
                      className="text-xs text-red-400 transition hover:text-red-300 disabled:opacity-40"
                    >
                      Clear project
                    </button>
                  </div>

                  <div className="max-h-64 space-y-2 overflow-y-auto">
                    {fileList.map((file) => (
                      <div
                        key={file.name}
                        className="flex items-center gap-3 rounded-lg border border-white/5 bg-white/[0.025] px-3 py-3"
                      >
                        <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-cyan-400/10 text-xs font-bold text-cyan-300">
                          PY
                        </span>

                        <div className="min-w-0 flex-1">
                          <p className="truncate text-xs font-medium text-slate-200">
                            {file.name}
                          </p>
                          <p className="mt-1 text-[10px] text-slate-500">
                            {(file.size / 1024).toFixed(2)} KB
                          </p>
                        </div>

                        <button
                          type="button"
                          onClick={() => removeFile(file.name)}
                          disabled={isLoading}
                          aria-label={`Remove ${file.name}`}
                          className="rounded-lg px-2 py-1 text-sm text-slate-500 transition hover:bg-red-400/10 hover:text-red-300 disabled:opacity-40"
                        >
                          ×
                        </button>
                      </div>
                    ))}
                  </div>

                  <div className="mt-4 flex items-center justify-between border-t border-white/5 pt-3 text-xs">
                    <span className="text-slate-500">
                      Total project size
                    </span>
                    <span className="font-medium text-cyan-300">
                      {(totalSize / 1024).toFixed(2)} KB / 500 KB
                    </span>
                  </div>
                </div>
              )}
            </div>

            {/* TESTING OBJECTIVE */}
            <div className="rounded-2xl border border-white/10 bg-[#0b0f18] p-5 md:p-6">
              <h3 className="text-sm font-semibold">
                Testing objective
              </h3>

              <p className="mt-1 text-xs text-slate-500">
                Tell the Testing Agent what to validate.
              </p>

              <textarea
                value={objective}
                onChange={(event) => setObjective(event.target.value)}
                disabled={isLoading}
                rows={5}
                maxLength={12000}
                placeholder="Describe the functions, APIs, edge cases and behaviours you want tested..."
                className="mt-4 w-full resize-y rounded-xl border border-white/10 bg-[#080b12] px-4 py-3 text-sm leading-7 text-slate-200 outline-none transition placeholder:text-slate-600 focus:border-cyan-400/40 disabled:opacity-50"
              />
            </div>

            {/* EXECUTION CONTROLS */}
            <div className="flex flex-col gap-4 rounded-2xl border border-white/10 bg-[#0b0f18] p-5 sm:flex-row sm:items-center sm:justify-between">

              <div>
                <p className="text-xs font-medium text-slate-300">
                  Execution timeout
                </p>

                <select
                  value={timeout}
                  onChange={(event) =>
                    setTimeoutValue(Number(event.target.value))
                  }
                  disabled={isLoading}
                  className="mt-2 rounded-lg border border-white/10 bg-[#080b12] px-3 py-2 text-xs text-slate-300 outline-none focus:border-cyan-400/40"
                >
                  <option value={15}>15 seconds</option>
                  <option value={30}>30 seconds</option>
                  <option value={45}>45 seconds</option>
                  <option value={60}>60 seconds</option>
                </select>
              </div>

              <button
                type="button"
                onClick={handleExecute}
                disabled={
                  isLoading ||
                  fileList.length === 0 ||
                  !objective.trim()
                }
                className="flex items-center justify-center gap-3 rounded-xl bg-cyan-400 px-6 py-3 text-sm font-semibold text-slate-950 transition hover:bg-cyan-300 disabled:cursor-not-allowed disabled:opacity-40"
              >
                {isLoading ? (
                  <>
                    <span className="h-4 w-4 animate-spin rounded-full border-2 border-slate-950/30 border-t-slate-950" />
                    Generating and testing...
                  </>
                ) : (
                  <>
                    <span>▶</span>
                    Generate and execute tests
                  </>
                )}
              </button>
            </div>

            {/* ERROR */}
            {error && (
              <div className="rounded-xl border border-red-400/20 bg-red-400/5 p-4">
                <p className="text-sm font-semibold text-red-300">
                  Testing request failed
                </p>
                <p className="mt-2 text-xs leading-6 text-red-200/70">
                  {error}
                </p>
              </div>
            )}

            {/* RESULTS */}
            {result && (
              <section className="overflow-hidden rounded-2xl border border-white/10 bg-[#0b0f18]">

                <div className="border-b border-white/10 p-5 md:p-6">
                  <div className="flex flex-wrap items-center justify-between gap-4">
                    <div>
                      <h3 className="text-sm font-semibold">
                        Test execution results
                      </h3>
                      <p className="mt-1 text-xs text-slate-500">
                        Actual Docker execution response
                      </p>
                    </div>

                    <span
                      className={`rounded-lg border px-3 py-1.5 text-xs font-semibold ${
                        result.execution.success
                          ? "border-emerald-400/20 bg-emerald-400/10 text-emerald-300"
                          : "border-red-400/20 bg-red-400/10 text-red-300"
                      }`}
                    >
                      {result.execution.success
                        ? "PASSED"
                        : result.execution.timed_out
                          ? "TIMED OUT"
                          : "FAILED"}
                    </span>
                  </div>

                  <div className="mt-5 grid grid-cols-2 gap-3 sm:grid-cols-3">
                    <div className="rounded-xl border border-white/5 bg-white/[0.025] p-3">
                      <p className="text-[10px] uppercase tracking-wider text-slate-500">
                        Exit code
                      </p>
                      <p className="mt-2 text-xl font-semibold text-slate-100">
                        {result.execution.exit_code ?? "—"}
                      </p>
                    </div>

                    <div className="rounded-xl border border-white/5 bg-white/[0.025] p-3">
                      <p className="text-[10px] uppercase tracking-wider text-slate-500">
                        Execution
                      </p>
                      <p className="mt-2 text-xl font-semibold text-slate-100">
                        {result.execution.success ? "Success" : "Failed"}
                      </p>
                    </div>

                    <div className="col-span-2 rounded-xl border border-white/5 bg-white/[0.025] p-3 sm:col-span-1">
                      <p className="text-[10px] uppercase tracking-wider text-slate-500">
                        Timeout
                      </p>
                      <p className="mt-2 text-xl font-semibold text-slate-100">
                        {result.execution.timed_out ? "Yes" : "No"}
                      </p>
                    </div>
                  </div>
                </div>

                {/* RESULT TABS */}
                <div className="flex gap-1 overflow-x-auto border-b border-white/10 px-4 pt-3">
                  {(
                    [
                      ["output", "Execution output"],
                      ["tests", "Generated tests"],
                      ["explanation", "Agent explanation"],
                    ] as const
                  ).map(([tab, label]) => (
                    <button
                      key={tab}
                      type="button"
                      onClick={() => setActiveTab(tab)}
                      className={`whitespace-nowrap rounded-t-lg px-4 py-3 text-xs font-medium transition ${
                        activeTab === tab
                          ? "border-b-2 border-cyan-400 bg-cyan-400/[0.05] text-cyan-300"
                          : "text-slate-500 hover:text-slate-200"
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>

                <div className="min-h-64 p-5 md:p-6">
                  {activeTab === "output" && (
                    <pre className="overflow-x-auto whitespace-pre-wrap break-words rounded-xl border border-white/5 bg-[#080b12] p-4 font-mono text-xs leading-6 text-slate-300">
                      {result.execution.output ||
                        "No execution output was returned."}
                    </pre>
                  )}

                  {activeTab === "tests" && (
                    <div className="relative">
                      <button
                        type="button"
                        onClick={() =>
                          navigator.clipboard.writeText(
                            result.generated_tests
                          )
                        }
                        className="absolute right-3 top-3 z-10 rounded-lg border border-white/10 bg-[#111722] px-3 py-2 text-[10px] text-slate-300 transition hover:border-cyan-400/30 hover:text-cyan-300"
                      >
                        Copy tests
                      </button>

                      <pre className="overflow-x-auto whitespace-pre-wrap break-words rounded-xl border border-white/5 bg-[#080b12] p-4 pt-14 font-mono text-xs leading-6 text-cyan-100">
                        {result.generated_tests}
                      </pre>
                    </div>
                  )}

                  {activeTab === "explanation" && (
                    <div className="markdown-content text-sm leading-7 text-slate-300">
                      <ReactMarkdown remarkPlugins={[remarkGfm]}>
                        {result.generated_response}
                      </ReactMarkdown>
                    </div>
                  )}
                </div>
              </section>
            )}
          </section>

          {/* RIGHT SIDEBAR */}
          <aside className="space-y-5">

            <div className="rounded-2xl border border-cyan-400/20 bg-cyan-400/[0.035] p-5">
              <div className="mb-4 flex h-10 w-10 items-center justify-center rounded-xl bg-cyan-400/10 text-lg text-cyan-300">
                ◇
              </div>

              <h3 className="text-sm font-semibold">
                Testing Agent
              </h3>

              <p className="mt-2 text-xs leading-6 text-slate-400">
                Analyses your Python project and generates executable
                pytest tests based on your testing objective.
              </p>
            </div>

            <div className="rounded-2xl border border-white/10 bg-[#0b0f18] p-5">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                Execution architecture
              </h3>

              <div className="mt-5 space-y-4">
                {[
                  ["01", "Project input", "Python source files"],
                  ["02", "AI test generation", "Gemini Testing Agent"],
                  ["03", "Test execution", "Restricted Docker runner"],
                  ["04", "Results", "Actual pytest output"],
                ].map(([number, title, description]) => (
                  <div key={number} className="flex gap-3">
                    <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-cyan-400/20 bg-cyan-400/5 text-[10px] font-semibold text-cyan-300">
                      {number}
                    </span>

                    <div>
                      <p className="text-xs font-medium text-slate-200">
                        {title}
                      </p>
                      <p className="mt-1 text-[10px] text-slate-500">
                        {description}
                      </p>
                    </div>
                  </div>
                ))}
              </div>
            </div>

            <div className="rounded-2xl border border-white/10 bg-[#0b0f18] p-5">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                Execution restrictions
              </h3>

              <ul className="mt-4 space-y-3 text-xs text-slate-400">
                {[
                  "Network access disabled",
                  "Read-only project mount",
                  "256 MB memory limit",
                  "1 CPU limit",
                  "Process limit enforced",
                  "Execution timeout enforced",
                ].map((item) => (
                  <li key={item} className="flex items-center gap-2">
                    <span className="text-emerald-400">✓</span>
                    {item}
                  </li>
                ))}
              </ul>

              <p className="mt-4 border-t border-white/5 pt-3 text-[10px] leading-5 text-slate-600">
                These are development execution restrictions,
                not a guarantee of production-grade sandbox security.
              </p>
            </div>

            <Link
              href="/"
              className="block rounded-xl border border-white/10 bg-white/[0.025] px-4 py-3 text-center text-xs text-slate-400 transition hover:border-cyan-400/30 hover:text-cyan-300"
            >
              ← Return to AI Workspace
            </Link>
          </aside>
        </div>
      </div>
    </main>
  );
}
