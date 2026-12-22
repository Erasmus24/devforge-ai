
"use client";

import {
  FormEvent,
  KeyboardEvent,
  useEffect,
  useRef,
  useState,
} from "react";

import Link from "next/link";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

type AgentMode =
  | "general"
  | "coding"
  | "debugging"
  | "testing"
  | "code-review";

type Message = {
  id: number;
  role: "user" | "assistant";
  content: string;
  agent?: AgentMode;
};

type ChatResponse = {
  answer: string;
};

const API_URL =
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

const starterPrompts = [
  {
    icon: "⌘",
    title: "Explain code",
    prompt: "Explain how React hooks work, with practical examples.",
    agent: "coding" as AgentMode,
  },
  {
    icon: "⌕",
    title: "Debug an issue",
    prompt:
      "Help me debug a Python function that is returning the wrong result. Explain the likely root cause and show me how to fix it.",
    agent: "debugging" as AgentMode,
  },
  {
    icon: "◇",
    title: "Write tests",
    prompt:
      "Write Pytest unit tests for a Python function. Include normal cases, boundary conditions, invalid inputs and edge cases. Explain each test.",
    agent: "testing" as AgentMode,
  },
  {
    icon: "◎",
    title: "Review code",
    prompt:
      "Review the following code for security vulnerabilities, bugs, performance problems and maintainability. Classify findings by severity and suggest improvements:\n\nPaste your code here.",
    agent: "code-review" as AgentMode,
  },
  {
    icon: "⚡",
    title: "Design a system",
    prompt: "Design a scalable architecture for an AI-powered SaaS application.",
    agent: "general" as AgentMode,
  },
];

const capabilities = [
  ["⌘", "Coding assistant"],
  ["⌕", "Debugging"],
  ["◇", "Test generation"],
  ["◎", "Code review"],
];

const agentDetails: Record<
  AgentMode,
  { name: string; description: string; placeholder: string }
> = {
  general: {
    name: "General AI",
    description: "General assistance",
    placeholder:
      "Ask DevForge AI anything about software engineering...",
  },
  coding: {
    name: "Coding Agent",
    description: "Software engineering",
    placeholder:
      "Ask the Coding Agent to write, explain or improve code...",
  },
  debugging: {
    name: "Debugging Agent",
    description: "Error analysis and troubleshooting",
    placeholder:
      "Paste your code, error message or stack trace for analysis...",
  },
  testing: {
    name: "Testing Agent",
    description: "Automated testing and quality assurance",
    placeholder:
      "Paste your code and ask the Testing Agent to generate or improve tests...",
  },
  "code-review": {
    name: "Code Review Agent",
    description: "Code quality, security and performance analysis",
    placeholder:
      "Paste your code and ask the Code Review Agent to inspect it...",
  },
};

const endpoints: Record<AgentMode, string> = {
  general: "/api/ai/chat",
  coding: "/api/ai/coding",
  debugging: "/api/ai/debugging",
  testing: "/api/ai/testing",
  "code-review": "/api/ai/code-review",
};

const navigationLinks = [
  {
    href: "/testing",
    icon: "▣",
    label: "Project Testing",
    description: "Generate and execute Python project tests in Docker",
  },
  {
    href: "/workflows",
    icon: "⌘",
    label: "Workflow Builder",
    description: "Design and execute visual AI workflows",
  },
  {
    href: "/ai-studio",
    icon: "✧",
    label: "AI Studio",
    description: "Explore, configure and experiment with generative AI models",
  },
  {
    href: "/model-studio",
    icon: "ML",
    label: "Model Studio",
    description: "Design machine learning pipelines, preprocess datasets and train models",
  },
  {
    href: "/history",
    icon: "◷",
    label: "Workflow History",
    description: "Previous agent workflows",
  },
  {
    href: "/analytics",
    icon: "▥",
    label: "Performance Analytics",
    description: "Execution metrics and insights",
  },
  {
    href: "/evaluation",
    icon: "◎",
    label: "Evaluation Dashboard",
    description: "Agent quality and evaluation results",
  },
  {
    href: "/knowledge",
    icon: "◈",
    label: "Knowledge Base",
    description: "Manage indexed documents and semantic search",
  },
];

export default function Home() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [prompt, setPrompt] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState("");
  const [selectedAgent, setSelectedAgent] =
    useState<AgentMode>("general");

  const bottomRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({
      behavior: "smooth",
    });
  }, [messages, isLoading]);

  async function handleSubmit(
    event: FormEvent<HTMLFormElement>
  ) {
    event.preventDefault();

    const userPrompt = prompt.trim();

    if (!userPrompt || isLoading) return;

    const activeAgent = selectedAgent;
    const endpoint = endpoints[activeAgent];

    const userMessage: Message = {
      id: Date.now(),
      role: "user",
      content: userPrompt,
      agent: activeAgent,
    };

    setMessages((previous) => [...previous, userMessage]);
    setPrompt("");
    setError("");
    setIsLoading(true);

    try {
      const response = await fetch(`${API_URL}${endpoint}`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          prompt: userPrompt,
        }),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          data.detail ||
            "The AI service could not process your request."
        );
      }

      const result = data as ChatResponse;

      if (!result.answer) {
        throw new Error("The AI returned an empty response.");
      }

      const assistantMessage: Message = {
        id: Date.now() + 1,
        role: "assistant",
        content: result.answer,
        agent: activeAgent,
      };

      setMessages((previous) => [
        ...previous,
        assistantMessage,
      ]);
    } catch (err) {
      const message =
        err instanceof Error
          ? err.message
          : "Something went wrong. Please try again.";

      setError(message);
    } finally {
      setIsLoading(false);
      textareaRef.current?.focus();
    }
  }

  function handleKeyDown(
    event: KeyboardEvent<HTMLTextAreaElement>
  ) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      event.currentTarget.form?.requestSubmit();
    }
  }

  function startNewChat() {
    setMessages([]);
    setPrompt("");
    setError("");
    setSelectedAgent("general");
    textareaRef.current?.focus();
  }

  function useStarterPrompt(
    value: string,
    agent: AgentMode
  ) {
    setPrompt(value);
    setSelectedAgent(agent);
    textareaRef.current?.focus();
  }

  return (
    <main className="flex min-h-screen bg-[#080b12] text-slate-100">

      {/* SIDEBAR */}
      <aside className="hidden w-72 shrink-0 flex-col border-r border-white/10 bg-[#0b0f18] p-5 md:flex">

        {/* LOGO */}
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-cyan-400/10 text-xl text-cyan-300 ring-1 ring-cyan-400/30 shadow-lg shadow-cyan-500/10">
            ⚡
          </div>

          <div>
            <h1 className="glow-logo font-semibold tracking-wide">
              DevForge AI
            </h1>

            <p className="text-xs text-slate-500">
              Software Engineering Agent
            </p>
          </div>
        </div>

        {/* NEW CONVERSATION */}
        <button
          onClick={startNewChat}
          className="glow-interactive mt-9 flex items-center justify-center gap-2 rounded-xl border border-cyan-400/30 bg-cyan-400/10 px-4 py-3 text-sm font-medium text-cyan-300 transition hover:bg-cyan-400/20"
        >
          <span>＋</span>
          New conversation
        </button>

        {/* WORKSPACE NAVIGATION */}
        <div className="mt-9">
          <p className="mb-4 text-xs font-semibold uppercase tracking-[0.2em] text-slate-500">
            Workspace
          </p>

          <div className="mb-2 flex items-center gap-3 rounded-lg border border-cyan-400/20 bg-cyan-400/[0.07] px-3 py-3 text-sm text-cyan-300">
            <span className="text-base">⌘</span>
            <span>AI Workspace</span>
            <span className="ml-auto h-1.5 w-1.5 rounded-full bg-cyan-400" />
          </div>

          {navigationLinks.map((item) => (
            <Link
              key={item.href}
              href={item.href}
              title={item.description}
              className="glow-interactive mb-2 flex items-center gap-3 rounded-lg border border-transparent px-3 py-3 text-sm text-slate-400 transition hover:border-cyan-400/20 hover:bg-white/5 hover:text-cyan-300"
            >
              <span className="text-base text-cyan-400">
                {item.icon}
              </span>
              {item.label}
            </Link>
          ))}
        </div>

        {/* CAPABILITIES */}
        <div className="mt-8">
          <p className="mb-4 text-xs font-semibold uppercase tracking-[0.2em] text-slate-500">
            AI capabilities
          </p>

          {capabilities.map(([icon, label]) => (
            <div
              key={label}
              className="mb-2 flex items-center gap-3 rounded-lg border border-transparent px-3 py-3 text-sm text-slate-400"
            >
              <span className="text-cyan-400">{icon}</span>
              {label}

              <span className="ml-auto text-[10px] text-slate-600">
                READY
              </span>
            </div>
          ))}
        </div>

        {/* SYSTEM STATUS */}
        <div className="mt-auto rounded-xl border border-white/10 bg-white/[0.03] p-4">
          <div className="flex items-center gap-2 text-sm font-medium">
            <span className="h-2 w-2 rounded-full bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.8)]" />
            System online
          </div>

          <p className="mt-2 text-xs leading-5 text-slate-500">
            Powered by Gemini and the DevForge AI backend.
          </p>
        </div>
      </aside>

      {/* MAIN WORKSPACE */}
      <section className="flex min-h-screen min-w-0 flex-1 flex-col">

        {/* HEADER */}
        <header className="flex h-16 items-center justify-between border-b border-white/10 px-5 md:px-8">
          <div>
            <p className="glow-heading text-sm font-medium">
              AI Workspace
            </p>

            <p className="text-xs text-slate-500">
              Your engineering copilot
            </p>
          </div>

          <div className="flex items-center gap-2 rounded-full border border-emerald-400/20 bg-emerald-400/5 px-3 py-1.5 text-xs text-emerald-300">
            <span className="h-1.5 w-1.5 rounded-full bg-emerald-400 shadow-[0_0_7px_rgba(52,211,153,0.8)]" />
            Ready
          </div>
        </header>

        {/* CHAT CONTENT */}
        <div className="flex flex-1 flex-col overflow-y-auto px-4 py-8 md:px-8">
          <div className="mx-auto flex w-full max-w-4xl flex-1 flex-col">

            {/* WELCOME SCREEN */}
            {messages.length === 0 ? (
              <div className="flex flex-1 flex-col justify-center py-10">

                <div className="mb-6 flex h-16 w-16 items-center justify-center rounded-2xl border border-cyan-400/20 bg-cyan-400/10 text-3xl text-cyan-300 shadow-lg shadow-cyan-950/30">
                  ⚡
                </div>

                <p className="mb-3 text-sm font-medium text-cyan-400">
                  DEVFORGE AI / ENGINEERING INTELLIGENCE
                </p>

                <h2 className="max-w-2xl text-3xl font-semibold leading-tight tracking-tight md:text-5xl">
                  Build better software.

                  <span className="typing-text block text-slate-500">
                    Think, code and debug with AI.
                  </span>
                </h2>

                <p className="mt-5 max-w-xl text-sm leading-7 text-slate-400">
                  Your AI software engineering assistant.
                  Ask questions, troubleshoot bugs, generate code,
                  write tests, review code and explore system architecture.
                </p>

                {/* STARTER PROMPTS */}
                <div className="mt-10 grid grid-cols-1 gap-3 sm:grid-cols-2">
                  {starterPrompts.map((item) => (
                    <button
                      key={item.title}
                      onClick={() =>
                        useStarterPrompt(item.prompt, item.agent)
                      }
                      className="glow-interactive group rounded-xl border border-white/10 bg-white/[0.025] p-4 text-left transition hover:border-cyan-400/40 hover:bg-cyan-400/[0.05]"
                    >
                      <span className="text-xl text-cyan-400 transition group-hover:text-cyan-200">
                        {item.icon}
                      </span>

                      <p className="mt-3 text-sm font-medium text-slate-200">
                        {item.title}
                      </p>

                      <p className="mt-1 text-xs leading-5 text-slate-500 group-hover:text-slate-400">
                        {item.prompt}
                      </p>

                      <p className="mt-2 text-[10px] uppercase tracking-wider text-cyan-500/70">
                        {agentDetails[item.agent].name}
                      </p>
                    </button>
                  ))}
                </div>
              </div>
            ) : (

              /* CHAT MESSAGES */
              <div className="space-y-8 pb-8">
                {messages.map((message) => (
                  <article
                    key={message.id}
                    className="flex gap-3 md:gap-4"
                  >
                    <div
                      className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-xl text-sm ${
                        message.role === "assistant"
                          ? "bg-cyan-400/10 text-cyan-300 ring-1 ring-cyan-400/20"
                          : "bg-violet-400/10 text-violet-300 ring-1 ring-violet-400/20"
                      }`}
                    >
                      {message.role === "assistant" ? "⚡" : "U"}
                    </div>

                    <div className="min-w-0 flex-1 pt-1">
                      <p className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-500">
                        {message.role === "assistant"
                          ? agentDetails[message.agent || "general"].name
                          : "You"}
                      </p>

                      <div
                        className={
                          message.role === "assistant"
                            ? "markdown-content"
                            : "whitespace-pre-wrap text-sm leading-7 text-slate-200"
                        }
                      >
                        {message.role === "assistant" ? (
                          <ReactMarkdown remarkPlugins={[remarkGfm]}>
                            {message.content}
                          </ReactMarkdown>
                        ) : (
                          message.content
                        )}
                      </div>
                    </div>
                  </article>
                ))}

                {/* LOADING INDICATOR */}
                {isLoading && (
                  <div className="flex gap-3">
                    <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-cyan-400/10 text-cyan-300">
                      ⚡
                    </div>

                    <div className="pt-2">
                      <p className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-500">
                        {agentDetails[selectedAgent].name} is working
                      </p>

                      <div className="flex gap-1.5">
                        {[0, 1, 2].map((dot) => (
                          <span
                            key={dot}
                            className="h-2 w-2 animate-bounce rounded-full bg-cyan-400"
                            style={{
                              animationDelay: `${dot * 150}ms`,
                            }}
                          />
                        ))}
                      </div>
                    </div>
                  </div>
                )}

                {/* ERROR MESSAGE */}
                {error && (
                  <div className="rounded-xl border border-red-400/20 bg-red-400/5 p-4 text-sm text-red-300">
                    <p className="font-medium">Request failed</p>

                    <p className="mt-1 text-red-200/70">
                      {error}
                    </p>

                    <button
                      onClick={() => setError("")}
                      className="mt-3 text-xs underline underline-offset-4"
                    >
                      Dismiss
                    </button>
                  </div>
                )}
              </div>
            )}

            <div ref={bottomRef} />
          </div>
        </div>

        {/* CHAT INPUT */}
        <div className="border-t border-white/10 bg-[#0b0f18] px-4 py-5 md:px-8">
          <div className="mx-auto max-w-4xl">

            {error && messages.length === 0 && (
              <p className="mb-3 text-sm text-red-300">
                {error}
              </p>
            )}

            <form
              onSubmit={handleSubmit}
              className="rounded-2xl border border-white/10 bg-[#111722] p-3 shadow-2xl shadow-black/20 transition focus-within:border-cyan-400/40 focus-within:shadow-cyan-950/20"
            >

              {/* AGENT SELECTOR */}
              <div className="mb-3 flex flex-wrap items-center justify-between gap-3 border-b border-white/5 px-2 pb-3">
                <div>
                  <p className="text-[10px] font-semibold uppercase tracking-[0.15em] text-slate-500">
                    Active AI agent
                  </p>

                  <p className="mt-1 text-xs text-cyan-400">
                    {agentDetails[selectedAgent].name} ·{" "}
                    {agentDetails[selectedAgent].description}
                  </p>
                </div>

                <select
                  value={selectedAgent}
                  onChange={(event) =>
                    setSelectedAgent(event.target.value as AgentMode)
                  }
                  disabled={isLoading}
                  aria-label="Select AI agent"
                  className="glow-interactive rounded-lg border border-cyan-400/20 bg-[#080b12] px-3 py-2 text-xs font-medium text-cyan-300 outline-none hover:border-cyan-400/50 disabled:opacity-50"
                >
                  <option value="general">General AI</option>
                  <option value="coding">Coding Agent</option>
                  <option value="debugging">Debugging Agent</option>
                  <option value="testing">Testing Agent</option>
                  <option value="code-review">Code Review Agent</option>
                </select>
              </div>

              <textarea
                ref={textareaRef}
                value={prompt}
                onChange={(event) => setPrompt(event.target.value)}
                onKeyDown={handleKeyDown}
                placeholder={agentDetails[selectedAgent].placeholder}
                rows={2}
                maxLength={12000}
                disabled={isLoading}
                className="max-h-40 min-h-16 w-full resize-y bg-transparent px-2 py-2 text-sm leading-6 text-slate-100 outline-none placeholder:text-slate-600 disabled:opacity-50"
              />

              <div className="flex items-center justify-between border-t border-white/5 pt-3">
                <p className="text-[11px] text-slate-600">
                  Enter to send · Shift + Enter for a new line
                </p>

                <button
                  type="submit"
                  disabled={!prompt.trim() || isLoading}
                  className="glow-interactive flex items-center gap-2 rounded-xl bg-cyan-400 px-4 py-2 text-sm font-semibold text-slate-950 transition hover:bg-cyan-300 disabled:cursor-not-allowed disabled:opacity-40"
                >
                  {isLoading ? "Working..." : "Send"}
                  <span>↑</span>
                </button>
              </div>
            </form>

            <p className="mt-3 text-center text-[10px] text-slate-600">
              DevForge AI can make mistakes. Review generated code
              before using it in production.
            </p>
          </div>
        </div>
      </section>
    </main>
  );
}
