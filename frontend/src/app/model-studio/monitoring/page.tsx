"use client";

import { useEffect, useMemo, useState } from "react";

const API_URL =
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

type Deployment = {
  deployment_id: string;
  deployment_name: string;
  model_name: string;
  model_version: string;
  alias: string | null;
  status: "ACTIVE" | "STOPPED" | "FAILED";
};

type Metrics = {
  total_requests?: number;
  completed_requests?: number;
  successful_requests?: number;
  failed_requests?: number;
  pending_requests?: number;
  success_rate_percent?: number;
  failure_rate_percent?: number;
  prediction_volume?: number;
  latency_sample_count?: number;
  average_latency_ms?: number | null;
  minimum_latency_ms?: number | null;
  maximum_latency_ms?: number | null;
};

type FeatureStatistics = {
  observed_count?: number;
  missing_count?: number;
  numeric_count?: number;
  categorical_count?: number;
  categories?: Record<string, number>;
  mean?: number | null;
  standard_deviation?: number | null;
  minimum?: number | null;
  maximum?: number | null;
};

type InputStatistics = {
  record_count?: number;
  feature_count?: number;
  features?: Record<string, FeatureStatistics>;
};

type OutputStatistics = {
  prediction_count?: number;
  numeric_prediction_count?: number;
  categorical_prediction_count?: number;
  missing_prediction_count?: number;
  mean?: number | null;
  standard_deviation?: number | null;
  minimum?: number | null;
  maximum?: number | null;
  class_distribution?: Record<string, number>;
};

type DriftFeature = {
  feature_type?: string;
  sample_count?: number;
  observed_count?: number;
  missing_count?: number;
  invalid_count?: number;
  psi?: number | null;
  drift_score?: number | null;
  drift_level?: string;
  status?: string;
  baseline_missing_rate?: number;
  production_missing_rate?: number;
};

type DriftResult = {
  overall_drift_level?: string;
  sample_confidence?: {
    observation_count?: number;
    minimum_observations?: number;
    status?: string;
  };
  features?: Record<string, DriftFeature>;
  unseen_features?: string[];
  baseline?: {
    training_rows?: number;
    feature_count?: number;
    created_at?: string | null;
  };
  production_data?: {
    prediction_request_count?: number;
    observation_count?: number;
    feature_count?: number;
    unseen_feature_count?: number;
  };
};

type Alert = {
  code?: string;
  severity?: string;
  message?: string;
  metric?: string;
  value?: number | string | null;
  threshold?: number | string | null;
};

type HealthResult = {
  deployment?: {
    deployment_id?: string;
    deployment_name?: string;
    model_name?: string;
    model_version?: string;
    status?: string;
  };
  health_status?: string;
  evaluated_at?: string;
  metrics?: Metrics;
  input_statistics?: InputStatistics;
  drift?: DriftResult | null;
  alert_count?: number;
  alerts?: Alert[];
};

type PerformanceResult = {
  input_statistics?: InputStatistics;
  output_statistics?: OutputStatistics;
};

type MetricsResult = {
  metrics?: Metrics;
};

type MonitoringDailyTrend = {
  date: string;
  snapshot_count: number;
  healthy_count: number;
  warning_count: number;
  critical_count: number;
  alert_count: number;
};

type MonitoringAnalytics = {
  filters: {
    deployment_id: string | null;
    start_time: string | null;
    end_time: string | null;
  };
  summary: {
    snapshot_count: number;
    alert_count: number;
    deployment_count: number;
  };
  health_distribution: Record<string, number>;
  alert_severity_distribution: Record<string, number>;
  deployment_breakdown: {
    deployment_id: string;
    snapshot_count: number;
  }[];
  daily_trends: MonitoringDailyTrend[];
};
async function apiRequest<T>(
  path: string,
  signal?: AbortSignal
): Promise<T> {
  const response = await fetch(`${API_URL}${path}`, {
    cache: "no-store",
    signal,
    headers: {
      Accept: "application/json",
    },
  });

  if (!response.ok) {
    const body = await response.json().catch(() => null);
    const detail = body?.detail;

    throw new Error(
      typeof detail === "string"
        ? detail
        : `Request failed (${response.status})`
    );
  }

  return response.json() as Promise<T>;
}

function formatNumber(value: number | null | undefined, digits = 2) {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return "—";
  }

  return value.toLocaleString(undefined, {
    maximumFractionDigits: digits,
  });
}

function formatPercent(value: number | null | undefined) {
  return value === null || value === undefined
    ? "—"
    : `${formatNumber(value)}%`;
}

function formatDate(value?: string) {
  if (!value) return "—";

  const date = new Date(value);

  return Number.isNaN(date.getTime())
    ? value
    : date.toLocaleString();
}

function statusColor(status?: string) {
  switch (status?.toUpperCase()) {
    case "HEALTHY":
    case "LOW":
    case "ACTIVE":
    case "INFO":
      return "#34d399";
    case "WARNING":
    case "MODERATE":
    case "STOPPED":
      return "#fbbf24";
    case "CRITICAL":
    case "SIGNIFICANT":
    case "FAILED":
      return "#fb7185";
    default:
      return "#94a3b8";
  }
}

function StatusPill({ value }: { value?: string }) {
  const color = statusColor(value);

  return (
    <span
      style={{
        display: "inline-flex",
        alignItems: "center",
        gap: 6,
        padding: "4px 8px",
        borderRadius: 20,
        border: `1px solid ${color}55`,
        background: `${color}15`,
        color,
        fontSize: 10,
        fontWeight: 800,
        letterSpacing: 0.4,
      }}
    >
      <span
        style={{
          width: 6,
          height: 6,
          borderRadius: "50%",
          background: color,
        }}
      />
      {(value || "UNKNOWN").replaceAll("_", " ")}
    </span>
  );
}

function MetricCard({
  label,
  value,
  detail,
  accent = "#22d3ee",
}: {
  label: string;
  value: string;
  detail?: string;
  accent?: string;
}) {
  return (
    <div style={styles.card}>
      <div style={styles.metricLabel}>{label}</div>
      <div
        style={{
          color: accent,
          fontSize: 20,
          fontWeight: 800,
          marginTop: 7,
          letterSpacing: -0.5,
        }}
      >
        {value}
      </div>
      {detail && (
        <div style={styles.mutedText}>{detail}</div>
      )}
    </div>
  );
}

function Section({
  title,
  description,
  children,
}: {
  title: string;
  description?: string;
  children: React.ReactNode;
}) {
  return (
    <section style={styles.section}>
      <div style={{ marginBottom: 16 }}>
        <h2 style={styles.sectionTitle}>{title}</h2>
        {description && (
          <p style={styles.mutedText}>{description}</p>
        )}
      </div>
      {children}
    </section>
  );
}

function EmptyState({ message }: { message: string }) {
  return (
    <div style={styles.emptyState}>
      {message}
    </div>
  );
}

export default function ModelMonitoringPage() {
  const [deployments, setDeployments] = useState<Deployment[]>([]);
  const [selectedDeployment, setSelectedDeployment] = useState("");
  const [health, setHealth] = useState<HealthResult | null>(null);
  const [metrics, setMetrics] = useState<MetricsResult | null>(null);
  const [performance, setPerformance] =
    useState<PerformanceResult | null>(null);
  const [drift, setDrift] = useState<DriftResult | null>(null);

  const [loadingDeployments, setLoadingDeployments] = useState(true);
  const [loadingDashboard, setLoadingDashboard] = useState(false);
  const [error, setError] = useState("");
  const [endpointErrors, setEndpointErrors] = useState<string[]>([]);
  const [refreshCount, setRefreshCount] = useState(0);
  // Historical monitoring analytics
  const [analytics, setAnalytics] =
    useState<MonitoringAnalytics | null>(null);
  const [analyticsDeployment, setAnalyticsDeployment] =
    useState("");
  const [analyticsStartDate, setAnalyticsStartDate] =
    useState("");
  const [analyticsEndDate, setAnalyticsEndDate] =
    useState("");
  const [loadingAnalytics, setLoadingAnalytics] =
    useState(false);
  const [analyticsError, setAnalyticsError] = useState("");


  useEffect(() => {
    const controller = new AbortController();

    async function loadDeployments() {
      setLoadingDeployments(true);
      setError("");

      try {
        const result = await apiRequest<Deployment[]>(
          "/api/ai/model-studio/deployments/",
          controller.signal
        );

        if (controller.signal.aborted) return;

        setDeployments(result);

        if (result.length > 0) {
          setSelectedDeployment((current) =>
            result.some((item) => item.deployment_id === current)
              ? current
              : result[0].deployment_id
          );
        } else {
          setSelectedDeployment("");
        }
      } catch (err) {
        if (controller.signal.aborted) return;

        setError(
          err instanceof Error
            ? err.message
            : "Unable to load deployments."
        );
      } finally {
        if (!controller.signal.aborted) {
          setLoadingDeployments(false);
        }
      }
    }

    loadDeployments();

    return () => controller.abort();
  }, []);



  useEffect(() => {
    if (!selectedDeployment) return;

    let active = true;
    const controller = new AbortController();

    async function refresh() {
      setLoadingDashboard(true);
      setError("");
      setEndpointErrors([]);

      const query = new URLSearchParams({
        deployment_id: selectedDeployment,
      }).toString();

      const endpoints = [
        `/api/ai/model-studio/monitoring/health?${query}`,
        `/api/ai/model-studio/monitoring/metrics?${query}`,
        `/api/ai/model-studio/monitoring/performance?${query}`,
        `/api/ai/model-studio/monitoring/drift?${query}`,
      ];

      const results = await Promise.allSettled(
        endpoints.map((path) =>
          apiRequest<Record<string, unknown>>(path, controller.signal)
        )
      );

      if (!active || controller.signal.aborted) return;

      const failures: string[] = [];
      const names = ["Health", "Metrics", "Performance", "Drift"];

      results.forEach((result, index) => {
        if (result.status === "rejected") {
          failures.push(
            `${names[index]}: ${
              result.reason instanceof Error
                ? result.reason.message
                : "Request failed"
            }`
          );
          return;
        }

        const data = result.value;

        if (index === 0) setHealth(data as HealthResult);
        if (index === 1) setMetrics(data as MetricsResult);
        if (index === 2) setPerformance(data as PerformanceResult);
        if (index === 3) setDrift(data as DriftResult);
      });

      setEndpointErrors(failures);

      if (failures.length === endpoints.length) {
        setError("All monitoring requests failed. Check the backend and deployment.");
      }

      setLoadingDashboard(false);
    }

    refresh();

    return () => {
      active = false;
      controller.abort();
    };
  }, [selectedDeployment, refreshCount]);

  // Load historical monitoring analytics independently.
  useEffect(() => {
    let active = true;
    const controller = new AbortController();

    async function loadAnalytics() {
      setLoadingAnalytics(true);
      setAnalyticsError("");

      try {
        const params = new URLSearchParams();

        if (analyticsDeployment) {
          params.set("deployment_id", analyticsDeployment);
        }

        const toLocalIso = (
          dateValue: string,
          endOfDay = false
        ) => {
          const [year, month, day] = dateValue
            .split("-")
            .map(Number);

          return new Date(
            year,
            month - 1,
            day,
            endOfDay ? 23 : 0,
            endOfDay ? 59 : 0,
            endOfDay ? 59 : 0,
            endOfDay ? 999 : 0
          ).toISOString();
        };

        if (analyticsStartDate) {
          params.set(
            "start_time",
            toLocalIso(analyticsStartDate)
          );
        }

        if (analyticsEndDate) {
          params.set(
            "end_time",
            toLocalIso(analyticsEndDate, true)
          );
        }

        const query = params.toString();
        const endpoint =
          "/api/ai/model-studio/monitoring/analytics";

        const result = await apiRequest<MonitoringAnalytics>(
          query ? `${endpoint}?${query}` : endpoint,
          controller.signal
        );

        if (!active) return;

        setAnalytics(result);
      } catch (err) {
        if (!active || controller.signal.aborted) return;

        setAnalyticsError(
          err instanceof Error
            ? err.message
            : "Unable to load historical monitoring analytics."
        );
      } finally {
        if (active) {
          setLoadingAnalytics(false);
        }
      }
    }

    loadAnalytics();

    return () => {
      active = false;
      controller.abort();
    };
  }, [
    analyticsDeployment,
    analyticsStartDate,
    analyticsEndDate,
    refreshCount,
  ]);
  const selected = useMemo(
    () =>
      deployments.find(
        (deployment) =>
          deployment.deployment_id === selectedDeployment
      ),
    [deployments, selectedDeployment]
  );

  const currentMetrics = metrics?.metrics || health?.metrics;
  const inputStats =
    performance?.input_statistics || health?.input_statistics;
  const outputStats = performance?.output_statistics;

  const features = Object.entries(inputStats?.features || {});
  const driftFeatures = Object.entries(drift?.features || {});

  const alerts = health?.alerts || [];

  return (
    <main style={styles.page}>
      <div style={styles.container}>
        <header style={styles.header}>
          <div>
            <div style={styles.eyebrow}>
              DEVFORGE AI / MODEL STUDIO
            </div>
            <h1 style={styles.title}>
              Model <span style={{ color: "#22d3ee" }}>Monitoring</span>
            </h1>
            <p style={styles.subtitle}>
              Production model health, prediction performance and data drift observability.
            </p>
          </div>

          <a
            href="/model-studio"
            style={{
              display: "inline-flex",
              alignItems: "center",
              padding: "7px 11px",
              border: "1px solid #334155",
              borderRadius: 6,
              background: "#111a27",
              color: "#cbd5e1",
              fontSize: 11,
              fontWeight: 700,
              textDecoration: "none",
              whiteSpace: "nowrap",
            }}
          >
            Back to Model Studio
          </a>

          <button
            type="button"
            onClick={() => setRefreshCount((value) => value + 1)}
            disabled={!selectedDeployment || loadingDashboard}
            style={{
              ...styles.button,
              opacity: !selectedDeployment || loadingDashboard ? 0.5 : 1,
            }}
          >
            {loadingDashboard ? "Refreshing..." : "↻ Refresh"}
          </button>
        </header>

        <div style={styles.toolbar}>
          <div style={{ flex: 1, minWidth: 220 }}>
            <label style={styles.label} htmlFor="deployment-select">
              SELECT DEPLOYMENT
            </label>
            <select
              id="deployment-select"
              value={selectedDeployment}
              onChange={(event) =>
                setSelectedDeployment(event.target.value)
              }
              disabled={loadingDeployments || deployments.length === 0}
              style={styles.select}
            >
              {deployments.length === 0 && (
                <option value="">No deployments available</option>
              )}
              {deployments.map((deployment) => (
                <option
                  key={deployment.deployment_id}
                  value={deployment.deployment_id}
                >
                  {deployment.deployment_name} — {deployment.model_name}
                </option>
              ))}
            </select>
          </div>

          {selected && (
            <div style={styles.deploymentInfo}>
              <div>
                <span style={styles.mutedText}>MODEL</span>
                <div style={styles.infoValue}>
                  {selected.model_name} · v{selected.model_version}
                </div>
              </div>
              <div>
                <span style={styles.mutedText}>DEPLOYMENT</span>
                <div style={styles.infoValue}>
                  <StatusPill value={selected.status} />
                </div>
              </div>
            </div>
          )}
        </div>

        {loadingDeployments && (
          <EmptyState message="Loading model deployments..." />
        )}

        {!loadingDeployments && deployments.length === 0 && !error && (
          <EmptyState message="No deployments found. Create a deployment in Model Studio to begin monitoring." />
        )}

        {error && (
          <div style={styles.errorBox}>
            <strong>Monitoring error</strong>
            <div>{error}</div>
          </div>
        )}

        {endpointErrors.length > 0 && (
          <div style={styles.warningBox}>
            <strong>Some monitoring data could not be loaded</strong>
            {endpointErrors.map((item) => (
              <div key={item}>{item}</div>
            ))}
          </div>
        )}

        <Section
          title="Historical Monitoring Analytics"
          description="Historical health snapshots, alert activity and monitoring trends across model deployments."
        >
          <div style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit, minmax(190px, 1fr))",
            gap: 12,
            marginBottom: 18,
          }}>
            <label style={{ ...styles.mutedText, display: "grid", gap: 7 }}>
              DEPLOYMENT
              <select
                value={analyticsDeployment}
                onChange={(event) => setAnalyticsDeployment(event.target.value)}
                style={styles.select}
              >
                <option value="">All deployments</option>
                {deployments.map((deployment) => (
                  <option
                    key={deployment.deployment_id}
                    value={deployment.deployment_id}
                  >
                    {deployment.deployment_name}
                  </option>
                ))}
              </select>
            </label>

            <label style={{ ...styles.mutedText, display: "grid", gap: 7 }}>
              START DATE
              <input
                type="date"
                value={analyticsStartDate}
                max={analyticsEndDate || undefined}
                onChange={(event) => setAnalyticsStartDate(event.target.value)}
                style={styles.input}
              />
            </label>

            <label style={{ ...styles.mutedText, display: "grid", gap: 7 }}>
              END DATE
              <input
                type="date"
                value={analyticsEndDate}
                min={analyticsStartDate || undefined}
                onChange={(event) => setAnalyticsEndDate(event.target.value)}
                style={styles.input}
              />
            </label>

            <div style={{ display: "flex", alignItems: "end", gap: 8 }}>
              <button
                type="button"
                onClick={() => {
                  setAnalyticsStartDate("");
                  setAnalyticsEndDate("");
                  setAnalyticsDeployment("");
                }}
                style={styles.button}
              >
                Clear filters
              </button>
              <button
                type="button"
                onClick={() => setRefreshCount((count) => count + 1)}
                disabled={loadingAnalytics}
                style={styles.button}
              >
                {loadingAnalytics ? "Loading..." : "Refresh"}
              </button>
            </div>
          </div>

          {analyticsError && (
            <div style={styles.errorBox}>
              {analyticsError}
            </div>
          )}

          {loadingAnalytics && !analytics && (
            <EmptyState message="Loading historical monitoring analytics..." />
          )}

          {analytics && (
            <>
              <div style={styles.metricGrid}>
                <MetricCard
                  label="HISTORICAL SNAPSHOTS"
                  value={formatNumber(analytics.summary.snapshot_count)}
                  detail="Recorded monitoring snapshots"
                  accent="#22d3ee"
                />
                <MetricCard
                  label="RECORDED ALERTS"
                  value={formatNumber(analytics.summary.alert_count)}
                  detail="Alerts within the selected period"
                  accent="#fbbf24"
                />
                <MetricCard
                  label="MONITORED DEPLOYMENTS"
                  value={formatNumber(analytics.summary.deployment_count)}
                  detail="Deployments represented in history"
                  accent="#34d399"
                />
              </div>

              <div style={{
                display: "grid",
                gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))",
                gap: 16,
                marginTop: 20,
              }}>
                <div style={styles.analyticsPanel}>
                  <h3 style={styles.analyticsHeading}>Health distribution</h3>
                  {Object.keys(analytics.health_distribution).length === 0 ? (
                    <EmptyState message="No historical health data available." />
                  ) : (
                    Object.entries(analytics.health_distribution).map(([status, count]) => {
                      const total = Object.values(analytics.health_distribution)
                        .reduce((sum, value) => sum + value, 0);
                      const percentage = total > 0 ? (count / total) * 100 : 0;

                      return (
                        <div key={status} style={{ marginBottom: 14 }}>
                          <div style={styles.analyticsBarLabel}>
                            <span>{status.replace(/_/g, " ")}</span>
                            <strong>{formatNumber(count)} · {percentage.toFixed(1)}%</strong>
                          </div>
                          <div style={styles.analyticsTrack}>
                            <div style={{
                              ...styles.analyticsBar,
                              width: `${percentage}%`,
                              background: statusColor(status),
                            }} />
                          </div>
                        </div>
                      );
                    })
                  )}
                </div>

                <div style={styles.analyticsPanel}>
                  <h3 style={styles.analyticsHeading}>Alert severity distribution</h3>
                  {Object.keys(analytics.alert_severity_distribution).length === 0 ? (
                    <EmptyState message="No historical alert data available." />
                  ) : (
                    Object.entries(analytics.alert_severity_distribution).map(([severity, count]) => {
                      const total = Object.values(analytics.alert_severity_distribution)
                        .reduce((sum, value) => sum + value, 0);
                      const percentage = total > 0 ? (count / total) * 100 : 0;

                      return (
                        <div key={severity} style={{ marginBottom: 14 }}>
                          <div style={styles.analyticsBarLabel}>
                            <span>{severity.replace(/_/g, " ")}</span>
                            <strong>{formatNumber(count)} · {percentage.toFixed(1)}%</strong>
                          </div>
                          <div style={styles.analyticsTrack}>
                            <div style={{
                              ...styles.analyticsBar,
                              width: `${percentage}%`,
                              background: statusColor(severity),
                            }} />
                          </div>
                        </div>
                      );
                    })
                  )}
                </div>
              </div>

              <div style={{ ...styles.analyticsPanel, marginTop: 16 }}>
                <h3 style={styles.analyticsHeading}>Daily monitoring trends</h3>
                {analytics.daily_trends.length === 0 ? (
                  <EmptyState message="No daily monitoring trends available for this period." />
                ) : (
                  <>
                    <div style={{
                      display: "flex",
                      flexWrap: "wrap",
                      gap: 14,
                      marginBottom: 18,
                    }}>
                      {[
                        ["Healthy", "#34d399"],
                        ["Warning", "#fbbf24"],
                        ["Critical", "#f87171"],
                      ].map(([label, color]) => (
                        <div key={label} style={{
                          display: "flex",
                          alignItems: "center",
                          gap: 6,
                          fontSize: 11,
                          color: "#94a3b8",
                        }}>
                          <span style={{
                            width: 9,
                            height: 9,
                            borderRadius: 2,
                            background: color,
                          }} />
                          {label}
                        </div>
                      ))}
                    </div>

                    <div style={{
                      display: "grid",
                      gridTemplateColumns: `repeat(${Math.min(analytics.daily_trends.length, 14)}, minmax(0, 1fr))`,
                      gap: 8,
                      alignItems: "end",
                      minHeight: 170,
                    }}>
                      {analytics.daily_trends.slice(-14).map((trend) => {
                        const total = trend.healthy_count +
                          trend.warning_count + trend.critical_count;
                        const maxTotal = Math.max(
                          1,
                          ...analytics.daily_trends.map((item) =>
                            item.healthy_count +
                            item.warning_count +
                            item.critical_count
                          )
                        );
                        const height = Math.max(4, (total / maxTotal) * 125);

                        return (
                          <div
                            key={trend.date}
                            title={`${trend.date}: ${trend.snapshot_count} snapshots, ${trend.alert_count} alerts`}
                            style={{
                              display: "flex",
                              flexDirection: "column",
                              alignItems: "center",
                              gap: 6,
                              minWidth: 0,
                            }}
                          >
                            <strong style={{ fontSize: 10, color: "#cbd5e1" }}>
                              {formatNumber(trend.snapshot_count)}
                            </strong>
                            <div style={{
                              width: "100%",
                              maxWidth: 38,
                              height,
                              display: "flex",
                              flexDirection: "column",
                              justifyContent: "flex-end",
                              overflow: "hidden",
                              borderRadius: "5px 5px 2px 2px",
                              background: "#1e293b",
                            }}>
                              {total > 0 && (
                                <>
                                  {trend.critical_count > 0 && (
                                    <div style={{
                                      height: `${(trend.critical_count / total) * 100}%`,
                                      background: "#f87171",
                                    }} />
                                  )}
                                  {trend.warning_count > 0 && (
                                    <div style={{
                                      height: `${(trend.warning_count / total) * 100}%`,
                                      background: "#fbbf24",
                                    }} />
                                  )}
                                  {trend.healthy_count > 0 && (
                                    <div style={{
                                      height: `${(trend.healthy_count / total) * 100}%`,
                                      background: "#34d399",
                                    }} />
                                  )}
                                </>
                              )}
                            </div>
                            <span style={{
                              fontSize: 9,
                              color: "#64748b",
                              whiteSpace: "nowrap",
                            }}>
                              {trend.date.slice(5)}
                            </span>
                            <span style={{ fontSize: 9, color: "#94a3b8" }}>
                              {trend.alert_count} alerts
                            </span>
                          </div>
                        );
                      })}
                    </div>
                  </>
                )}
              </div>

              <div style={{ ...styles.analyticsPanel, marginTop: 16 }}>
                <h3 style={styles.analyticsHeading}>Deployment breakdown</h3>
                {analytics.deployment_breakdown.length === 0 ? (
                  <EmptyState message="No deployment breakdown is available." />
                ) : (
                  <div style={{ overflowX: "auto" }}>
                    <table style={styles.table}>
                      <thead>
                        <tr>
                          <th style={styles.th}>DEPLOYMENT ID</th>
                          <th style={styles.th}>SNAPSHOTS</th>
                        </tr>
                      </thead>
                      <tbody>
                        {analytics.deployment_breakdown.map((item) => {
                          const deployment = deployments.find(
                            (entry) => entry.deployment_id === item.deployment_id
                          );

                          return (
                            <tr key={item.deployment_id}>
                              <td style={styles.td}>
                                {deployment?.deployment_name || item.deployment_id}
                              </td>
                              <td style={styles.td}>
                                {formatNumber(item.snapshot_count)}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            </>
          )}

          {!analytics && !loadingAnalytics && !analyticsError && (
            <EmptyState message="No historical monitoring analytics are available yet." />
          )}
        </Section>
        {selectedDeployment && (
          <>
            <Section
              title="Model health"
              description="Combined assessment of deployment status, prediction operations, input quality and drift."
            >
              <div style={styles.healthPanel}>
                <div>
                  <div style={styles.metricLabel}>OVERALL HEALTH</div>
                  <div style={{ marginTop: 10 }}>
                    <StatusPill value={health?.health_status || "LOADING"} />
                  </div>
                  <div style={styles.mutedText}>
                    Last evaluated: {formatDate(health?.evaluated_at)}
                  </div>
                </div>

                <div style={styles.healthDivider} />

                <div>
                  <div style={styles.metricLabel}>ACTIVE ALERTS</div>
                  <div style={styles.healthNumber}>
                    {formatNumber(health?.alert_count)}
                  </div>
                </div>

                <div style={styles.healthDivider} />

                <div>
                  <div style={styles.metricLabel}>DRIFT STATUS</div>
                  <div style={{ marginTop: 10 }}>
                    <StatusPill
                      value={
                        drift?.overall_drift_level ||
                        health?.drift?.overall_drift_level ||
                        "UNKNOWN"
                      }
                    />
                  </div>
                </div>
              </div>
            </Section>

            <Section
              title="Prediction operations"
              description="Request throughput, execution outcomes and response latency."
            >
              <div style={styles.metricGrid}>
                <MetricCard
                  label="TOTAL REQUESTS"
                  value={formatNumber(currentMetrics?.total_requests)}
                  detail={`${formatNumber(currentMetrics?.pending_requests)} pending`}
                />
                <MetricCard
                  label="SUCCESSFUL"
                  value={formatNumber(currentMetrics?.successful_requests)}
                  detail={formatPercent(currentMetrics?.success_rate_percent)}
                  accent="#34d399"
                />
                <MetricCard
                  label="FAILED"
                  value={formatNumber(currentMetrics?.failed_requests)}
                  detail={formatPercent(currentMetrics?.failure_rate_percent)}
                  accent="#fb7185"
                />
                <MetricCard
                  label="PREDICTION VOLUME"
                  value={formatNumber(currentMetrics?.prediction_volume)}
                  detail={`${formatNumber(currentMetrics?.completed_requests)} completed requests`}
                />
                <MetricCard
                  label="AVERAGE LATENCY"
                  value={
                    currentMetrics?.average_latency_ms == null
                      ? "—"
                      : `${formatNumber(currentMetrics.average_latency_ms)} ms`
                  }
                  detail={`${formatNumber(currentMetrics?.latency_sample_count)} latency samples`}
                  accent="#a78bfa"
                />
                <MetricCard
                  label="LATENCY RANGE"
                  value={
                    currentMetrics?.minimum_latency_ms == null ||
                    currentMetrics?.maximum_latency_ms == null
                      ? "—"
                      : `${formatNumber(currentMetrics.minimum_latency_ms)}–${formatNumber(currentMetrics.maximum_latency_ms)} ms`
                  }
                  detail="Minimum to maximum"
                  accent="#fbbf24"
                />
              </div>
            </Section>

            <Section
              title="Input feature quality"
              description="Observed values, missing values and statistical summaries for production inputs."
            >
              <div style={styles.summaryStrip}>
                <div>
                  <span style={styles.mutedText}>INPUT RECORDS</span>
                  <strong style={styles.summaryValue}>
                    {formatNumber(inputStats?.record_count)}
                  </strong>
                </div>
                <div>
                  <span style={styles.mutedText}>FEATURES</span>
                  <strong style={styles.summaryValue}>
                    {formatNumber(inputStats?.feature_count)}
                  </strong>
                </div>
              </div>

              {features.length === 0 ? (
                <EmptyState message="No input feature statistics are available for this deployment yet." />
              ) : (
                <div style={styles.tableWrap}>
                  <table style={styles.table}>
                    <thead>
                      <tr>
                        <th style={styles.th}>Feature</th>
                        <th style={styles.th}>Observed</th>
                        <th style={styles.th}>Missing</th>
                        <th style={styles.th}>Mean</th>
                        <th style={styles.th}>Minimum</th>
                        <th style={styles.th}>Maximum</th>
                      </tr>
                    </thead>
                    <tbody>
                      {features.map(([name, feature]) => {
                        const total =
                          (feature.observed_count || 0) +
                          (feature.missing_count || 0);
                        const missingRate =
                          total > 0
                            ? ((feature.missing_count || 0) / total) * 100
                            : 0;

                        return (
                          <tr key={name}>
                            <td style={styles.td}>
                              <strong>{name}</strong>
                              <div style={styles.mutedText}>
                                {feature.numeric_count || 0} numeric ·{" "}
                                {feature.categorical_count || 0} categorical
                              </div>
                              <div style={styles.progressTrack}>
                                <div
                                  style={{
                                    ...styles.progressFill,
                                    width: `${Math.min(100, missingRate)}%`,
                                    background:
                                      missingRate >= 25
                                        ? "#fb7185"
                                        : missingRate >= 10
                                          ? "#fbbf24"
                                          : "#34d399",
                                  }}
                                />
                              </div>
                            </td>
                            <td style={styles.td}>
                              {formatNumber(feature.observed_count)}
                            </td>
                            <td style={styles.td}>
                              {formatNumber(feature.missing_count)}
                              <div style={styles.mutedText}>
                                {formatPercent(missingRate)}
                              </div>
                            </td>
                            <td style={styles.td}>
                              {formatNumber(feature.mean)}
                            </td>
                            <td style={styles.td}>
                              {formatNumber(feature.minimum)}
                            </td>
                            <td style={styles.td}>
                              {formatNumber(feature.maximum)}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              )}
            </Section>

            <Section
              title="Prediction output distribution"
              description="Summary statistics and class distribution from successful predictions."
            >
              {outputStats ? (
                <>
                  <div style={styles.metricGrid}>
                    <MetricCard
                      label="PREDICTIONS"
                      value={formatNumber(outputStats.prediction_count)}
                    />
                    <MetricCard
                      label="NUMERIC OUTPUTS"
                      value={formatNumber(outputStats.numeric_prediction_count)}
                      accent="#34d399"
                    />
                    <MetricCard
                      label="CATEGORICAL OUTPUTS"
                      value={formatNumber(outputStats.categorical_prediction_count)}
                      accent="#a78bfa"
                    />
                    <MetricCard
                      label="MISSING OUTPUTS"
                      value={formatNumber(outputStats.missing_prediction_count)}
                      accent="#fbbf24"
                    />
                  </div>

                  <div style={{ ...styles.card, marginTop: 12 }}>
                    <h3 style={styles.cardTitle}>Class distribution</h3>
                    {Object.entries(outputStats.class_distribution || {}).length === 0 ? (
                      <EmptyState message="No categorical prediction classes found." />
                    ) : (
                      Object.entries(outputStats.class_distribution || {})
                        .sort((a, b) => b[1] - a[1])
                        .map(([name, count]) => {
                          const total = outputStats.prediction_count || 1;
                          const percentage = (count / total) * 100;

                          return (
                            <div key={name} style={styles.distributionRow}>
                              <div style={styles.distributionLabel}>
                                <span>{name}</span>
                                <span>{formatNumber(count)} · {formatPercent(percentage)}</span>
                              </div>
                              <div style={styles.progressTrack}>
                                <div
                                  style={{
                                    ...styles.progressFill,
                                    width: `${Math.min(100, percentage)}%`,
                                    background: "#22d3ee",
                                  }}
                                />
                              </div>
                            </div>
                          );
                        })
                    )}
                  </div>
                </>
              ) : (
                <EmptyState message="Prediction output statistics are not available yet." />
              )}
            </Section>

            <Section
              title="Data drift detection"
              description="Comparison of production feature distributions against the training baseline."
            >
              <div style={styles.healthPanel}>
                <div>
                  <div style={styles.metricLabel}>OVERALL DRIFT</div>
                  <div style={{ marginTop: 10 }}>
                    <StatusPill value={drift?.overall_drift_level || "UNKNOWN"} />
                  </div>
                </div>
                <div style={styles.healthDivider} />
                <div>
                  <div style={styles.metricLabel}>BASELINE FEATURES</div>
                  <div style={styles.healthNumber}>
                    {formatNumber(drift?.baseline?.feature_count)}
                  </div>
                </div>
                <div style={styles.healthDivider} />
                <div>
                  <div style={styles.metricLabel}>UNSEEN FEATURES</div>
                  <div style={styles.healthNumber}>
                    {formatNumber(drift?.production_data?.unseen_feature_count)}
                  </div>
                </div>
                <div style={styles.healthDivider} />
                <div>
                  <div style={styles.metricLabel}>PRODUCTION OBSERVATIONS</div>
                  <div style={styles.healthNumber}>
                    {formatNumber(drift?.production_data?.observation_count)}
                  </div>
                </div>
              </div>

              <div style={{ ...styles.card, marginTop: 14 }}>
                <h3 style={styles.cardTitle}>Drift sample confidence</h3>
                <div style={{ marginTop: 10 }}>
                  <StatusPill
                    value={
                      drift?.sample_confidence?.status ||
                      "CONFIDENCE_UNAVAILABLE"
                    }
                  />
                </div>
                <p style={styles.mutedText}>
                  {formatNumber(
                    drift?.sample_confidence?.observation_count
                  )}{" "}
                  of{" "}
                  {formatNumber(
                    drift?.sample_confidence?.minimum_observations
                  )}{" "}
                  minimum observations collected.
                </p>
                <p style={styles.mutedText}>
                  The minimum observation threshold is an operational
                  confidence indicator, not a statistical guarantee. Raw
                  feature drift scores remain visible below.
                </p>
              </div>

              <div style={{ ...styles.card, marginTop: 14 }}>
                <h3 style={styles.cardTitle}>Feature drift results</h3>
                {driftFeatures.length === 0 ? (
                  <EmptyState message="No feature drift results are available. A training baseline and production observations may be required." />
                ) : (
                  <div style={styles.tableWrap}>
                    <table style={styles.table}>
                      <thead>
                        <tr>
                          <th style={styles.th}>Feature</th>
                          <th style={styles.th}>Type</th>
                          <th style={styles.th}>Drift level</th>
                          <th style={styles.th}>Drift score</th>
                          <th style={styles.th}>PSI</th>
                          <th style={styles.th}>Missing</th>
                        </tr>
                      </thead>
                      <tbody>
                        {driftFeatures.map(([name, feature]) => (
                          <tr key={name}>
                            <td style={styles.td}>
                              <strong>{name}</strong>
                              {feature.status && (
                                <div style={styles.mutedText}>
                                  {feature.status.replaceAll("_", " ")}
                                </div>
                              )}
                            </td>
                            <td style={styles.td}>
                              {feature.feature_type || "—"}
                            </td>
                            <td style={styles.td}>
                              <StatusPill value={feature.drift_level} />
                            </td>
                            <td style={styles.td}>
                              {formatNumber(feature.drift_score, 4)}
                            </td>
                            <td style={styles.td}>
                              {formatNumber(feature.psi, 4)}
                            </td>
                            <td style={styles.td}>
                              {formatNumber(feature.missing_count)}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>

              {(drift?.unseen_features || []).length > 0 && (
                <div style={styles.warningBox}>
                  <strong>Unseen production features detected</strong>
                  <div>
                    {drift?.unseen_features?.join(", ")}
                  </div>
                </div>
              )}

              {drift?.baseline && (
                <p style={styles.mutedText}>
                  Baseline: {formatNumber(drift.baseline.training_rows)} training rows ·{" "}
                  {formatNumber(drift.baseline.feature_count)} features ·{" "}
                  Created {formatDate(drift.baseline.created_at || undefined)}
                </p>
              )}
            </Section>

            <Section
              title="Health alerts"
              description="Threshold-based warnings and critical conditions identified by model health evaluation."
            >
              {alerts.length === 0 ? (
                <EmptyState message="No health alerts were reported for this deployment." />
              ) : (
                <div style={{ display: "grid", gap: 10 }}>
                  {alerts.map((alert, index) => {
                    const color = statusColor(alert.severity);

                    return (
                      <div
                        key={`${alert.code || "alert"}-${index}`}
                        style={{
                          ...styles.alert,
                          borderLeft: `3px solid ${color}`,
                        }}
                      >
                        <div style={styles.alertHeader}>
                          <strong>{alert.code || "MODEL ALERT"}</strong>
                          <StatusPill value={alert.severity} />
                        </div>
                        <div style={styles.alertMessage}>
                          {alert.message || "No alert description provided."}
                        </div>
                        <div style={styles.mutedText}>
                          Metric: {alert.metric || "—"} · Value:{" "}
                          {alert.value == null ? "—" : String(alert.value)} · Threshold:{" "}
                          {alert.threshold == null ? "—" : String(alert.threshold)}
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </Section>

            <footer style={styles.footer}>
              DevForge AI · Model Monitoring ·{" "}
              {selected?.deployment_name || selectedDeployment}
              {loadingDashboard ? " · Updating..." : " · Dashboard ready"}
            </footer>
          </>
        )}
      </div>
    </main>
  );
}

const styles: Record<string, React.CSSProperties> = {
  page: {
    minHeight: "100vh",
    background: "#080b12",
    color: "#e2e8f0",
    padding: "24px 20px 40px",
    fontFamily: "Arial, Helvetica, sans-serif",
  },
  container: {
    maxWidth: 1440,
    margin: "0 auto",
  },
  header: {
    display: "flex",
    justifyContent: "space-between",
    alignItems: "center",
    gap: 14,
    flexWrap: "wrap",
    marginBottom: 20,
  },
  eyebrow: {
    color: "#22d3ee",
    fontSize: 10,
    fontWeight: 800,
    letterSpacing: 2,
    marginBottom: 7,
  },
  title: {
    fontSize: 18,
    fontWeight: 800,
    letterSpacing: -0.4,
    margin: 0,
  },
  subtitle: {
    color: "#94a3b8",
    fontSize: 11,
    marginTop: 7,
  },
  button: {
    background: "linear-gradient(135deg, #0891b2, #0e7490)",
    border: "1px solid #22d3ee",
    color: "#ecfeff",
    padding: "7px 10px",
    borderRadius: 6,
    fontSize: 11,
    lineHeight: 1.4,
    fontWeight: 700,
    cursor: "pointer",
  },
  toolbar: {
    display: "flex",
    alignItems: "end",
    flexWrap: "wrap",
    gap: 16,
    padding: 14,
    background: "#0b1220",
    border: "1px solid #1e293b",
    borderRadius: 9,
    marginBottom: 20,
  },
  label: {
    display: "block",
    color: "#64748b",
    fontSize: 10,
    fontWeight: 800,
    letterSpacing: 1,
    marginBottom: 6,
  },
  select: {
    width: "100%",
    background: "#080f1b",
    color: "#e2e8f0",
    border: "1px solid #334155",
    borderRadius: 6,
    padding: "8px 10px",
    fontSize: 11,
  },
  deploymentInfo: {
    display: "flex",
    flexWrap: "wrap",
    gap: 18,
    alignItems: "center",
  },
  infoValue: {
    marginTop: 4,
    fontSize: 11,
    fontWeight: 700,
  },
  section: {
    marginTop: 22,
  },
  sectionTitle: {
    fontSize: 13,
    fontWeight: 800,
    margin: 0,
  },
  mutedText: {
    color: "#64748b",
    fontSize: 11,
    marginTop: 6,
    lineHeight: 1.6,
  },
  card: {
    background: "linear-gradient(145deg, #0d1522, #0a101a)",
    border: "1px solid #1e293b",
    borderRadius: 9,
    padding: 14,
    minWidth: 0,
  },
  metricGrid: {
    display: "grid",
    gridTemplateColumns: "repeat(auto-fit, minmax(175px, 1fr))",
    gap: 10,
  },
  metricLabel: {
    color: "#64748b",
    fontSize: 10,
    fontWeight: 800,
    letterSpacing: 0.8,
  },
  healthPanel: {
    display: "flex",
    alignItems: "center",
    flexWrap: "wrap",
    gap: 20,
    background: "linear-gradient(145deg, #0d1726, #0a111d)",
    border: "1px solid #1e293b",
    borderRadius: 9,
    padding: 15,
  },
  healthDivider: {
    width: 1,
    height: 45,
    background: "#263449",
  },
  healthNumber: {
    fontSize: 19,
    fontWeight: 800,
    color: "#e2e8f0",
    marginTop: 8,
  },
  summaryStrip: {
    display: "flex",
    gap: 22,
    flexWrap: "wrap",
    background: "#0b1220",
    border: "1px solid #1e293b",
    borderRadius: 9,
    padding: 13,
    marginBottom: 12,
  },
  summaryValue: {
    display: "block",
    fontSize: 17,
    marginTop: 4,
  },
  tableWrap: {
    overflowX: "auto",
    border: "1px solid #1e293b",
    borderRadius: 10,
    background: "#0b1220",
  },
  table: {
    width: "100%",
    borderCollapse: "collapse",
    textAlign: "left",
    fontSize: 11,
  },
  th: {
    color: "#94a3b8",
    fontSize: 10,
    textTransform: "uppercase",
    letterSpacing: 0.6,
    padding: "9px 11px",
    background: "#101a2a",
    borderBottom: "1px solid #263449",
    whiteSpace: "nowrap",
  },
  td: {
    padding: "9px 11px",
    borderBottom: "1px solid #1e293b",
    color: "#cbd5e1",
    verticalAlign: "middle",
    whiteSpace: "nowrap",
  },
  progressTrack: {
    width: "100%",
    height: 5,
    background: "#1e293b",
    borderRadius: 5,
    overflow: "hidden",
    marginTop: 7,
  },
  progressFill: {
    height: "100%",
    borderRadius: 5,
    transition: "width 0.3s ease",
  },
  cardTitle: {
    fontSize: 12,
    fontWeight: 800,
    margin: "0 0 12px",
  },
  distributionRow: {
    marginBottom: 11,
  },
  distributionLabel: {
    display: "flex",
    justifyContent: "space-between",
    gap: 12,
    color: "#cbd5e1",
    fontSize: 11,
    marginBottom: 6,
  },
  alert: {
    background: "#0d1522",
    border: "1px solid #1e293b",
    borderRadius: 8,
    padding: 12,
  },
  alertHeader: {
    display: "flex",
    justifyContent: "space-between",
    alignItems: "center",
    gap: 12,
    fontSize: 11,
  },
  alertMessage: {
    color: "#cbd5e1",
    fontSize: 11,
    marginTop: 8,
    lineHeight: 1.5,
  },
  emptyState: {
    padding: 16,
    border: "1px dashed #334155",
    borderRadius: 8,
    color: "#64748b",
    fontSize: 11,
    textAlign: "center",
    background: "#0b1220",
  },
  errorBox: {
    padding: 12,
    border: "1px solid #fb718555",
    background: "#fb718510",
    color: "#fda4af",
    borderRadius: 9,
    fontSize: 11,
    lineHeight: 1.6,
    marginBottom: 12,
  },
  warningBox: {
    padding: 12,
    border: "1px solid #fbbf2455",
    background: "#fbbf2410",
    color: "#fcd34d",
    borderRadius: 9,
    fontSize: 11,
    lineHeight: 1.6,
    marginTop: 12,
  },
  input: {
    width: "100%",
    background: "#080f1b",
    color: "#e2e8f0",
    border: "1px solid #334155",
    borderRadius: 6,
    padding: "8px 10px",
    fontSize: 11,
  },
  analyticsPanel: {
    background: "linear-gradient(145deg, #0d1522, #0a101a)",
    border: "1px solid #1e293b",
    borderRadius: 9,
    padding: 15,
    minWidth: 0,
  },
  analyticsHeading: {
    fontSize: 12,
    fontWeight: 800,
    color: "#e2e8f0",
    margin: "0 0 16px",
  },
  analyticsBarLabel: {
    display: "flex",
    justifyContent: "space-between",
    gap: 12,
    color: "#cbd5e1",
    fontSize: 11,
    marginBottom: 6,
    textTransform: "capitalize",
  },
  analyticsTrack: {
    width: "100%",
    height: 7,
    background: "#1e293b",
    borderRadius: 7,
    overflow: "hidden",
  },
  analyticsBar: {
    height: "100%",
    borderRadius: 7,
    transition: "width 0.3s ease",
  },  footer: {
    borderTop: "1px solid #1e293b",
    color: "#475569",
    fontSize: 10,
    paddingTop: 14,
    marginTop: 28,
    letterSpacing: 0.4,
  },
};
