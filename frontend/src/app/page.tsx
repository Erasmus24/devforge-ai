
"use client";

import {
  FormEvent,
  KeyboardEvent,
  useEffect,
  useRef,
  useState,
} from "react";

import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

type Message = {
  id: number;
  role: "user" | "assistant";
  content: string;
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
  },
  {
    icon: "⌕",
    title: "Debug an issue",
    prompt: "Help me debug a Python function that is returning the wrong result.",
  },
  {
    icon: "◇",
    title: "Write tests",
    prompt: "Show me how to write unit tests for a FastAPI endpoint using Pytest.",
  },
  {
    icon: "⚡",
    title: "Design a system",
    prompt: "Design a scalable architecture for an AI-powered SaaS application.",
  },
];

const capabilities = [
  ["⌘", "Coding assistant"],
  ["⌕", "Debugging"],
  ["◇", "Test generation"],
  ["◎", "Code review"],
];

export default function Home() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [prompt, setPrompt] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState("");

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

    const userMessage: Message = {
      id: Date.now(),
      role: "user",
      content: userPrompt,
    };

    setMessages((previous) => [...previous, userMessage]);
    setPrompt("");
    setError("");
    setIsLoading(true);

    try {
      const response = await fetch(`${API_URL}/api/ai/chat`, {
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
    textareaRef.current?.focus();
  }

  function useStarterPrompt(value: string) {
    setPrompt(value);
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

        {/* CAPABILITIES */}
        <div className="mt-10">
          <p className="mb-4 text-xs font-semibold uppercase tracking-[0.2em] text-slate-500">
            AI capabilities
          </p>

          {capabilities.map(([icon, label]) => (
            <div
              key={label}
              className="glow-interactive mb-2 flex cursor-pointer items-center gap-3 rounded-lg border border-transparent px-3 py-3 text-sm text-slate-400 transition hover:bg-white/5 hover:text-slate-200"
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

                {/* MAIN HEADING */}
                <h2 className="max-w-2xl text-3xl font-semibold leading-tight tracking-tight md:text-5xl">
                  Build better software.

                  {/* TYPING EFFECT */}
                  <span className="typing-text block text-slate-500">
                    Think, code and debug with AI.
                  </span>
                </h2>

                <p className="mt-5 max-w-xl text-sm leading-7 text-slate-400">
                  Your AI software engineering assistant.
                  Ask questions, troubleshoot bugs, generate code,
                  write tests and explore system architecture.
                </p>

                {/* STARTER PROMPTS */}
                <div className="mt-10 grid grid-cols-1 gap-3 sm:grid-cols-2">
                  {starterPrompts.map((item) => (
                    <button
                      key={item.title}
                      onClick={() => useStarterPrompt(item.prompt)}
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
                          ? "DevForge AI"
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
                        DevForge AI is thinking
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
              <textarea
                ref={textareaRef}
                value={prompt}
                onChange={(event) => setPrompt(event.target.value)}
                onKeyDown={handleKeyDown}
                placeholder="Ask DevForge AI anything about software engineering..."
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
