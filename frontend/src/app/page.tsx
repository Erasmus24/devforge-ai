"use client";

import { useEffect, useState } from "react";

interface HealthResponse {
  status: string;
  service: string;
}

export default function Home() {
  const [health, setHealth] =
    useState<HealthResponse | null>(null);

  const [loading, setLoading] = useState(true);

  useEffect(() => {
    fetch("http://127.0.0.1:8000/api/health")
      .then((response) => {
        if (!response.ok) {
          throw new Error("Backend unavailable");
        }
        return response.json();
      })
      .then((data: HealthResponse) => setHealth(data))
      .catch(() => setHealth(null))
      .finally(() => setLoading(false));
  }, []);

  return (
    <main className="min-h-screen bg-slate-950 text-white p-10">
      <div className="max-w-5xl mx-auto">

        <h1 className="text-4xl font-bold text-blue-400">
          DEVFORGE AI
        </h1>

        <p className="mt-3 text-slate-400">
          Your AI-powered Software Engineering Assistant.
        </p>

        <div className="mt-10 rounded-xl border border-slate-800 bg-slate-900 p-6">

          <h2 className="text-xl font-semibold">
            System Status
          </h2>

          {loading ? (
            <p className="mt-4 text-slate-400">
              Connecting to backend...
            </p>
          ) : health ? (
            <p className="mt-4 text-green-400">
              ● {health.service} is {health.status}
            </p>
          ) : (
            <p className="mt-4 text-red-400">
              ● Backend connection failed
            </p>
          )}

        </div>

      </div>
    </main>
  );
}
