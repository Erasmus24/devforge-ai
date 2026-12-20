"use client";

import { useCallback, useEffect, useMemo, useState } from "react";

const API_URL =
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

type ModelVersion = {
  version: string;
  status: string;
  current_stage?: string;
  aliases?: string[];
  description?: string | null;
  run_id?: string;
};

type RegisteredModel = {
  name: string;
  description: string | null;
  latest_versions: ModelVersion[];
};

type ModelDetails = {
  name: string;
  aliases: Record<string, string>;
  versions: ModelVersion[];
};

type Deployment = {
  deployment_id: string;
  deployment_name: string;
  model_name: string;
  model_version: string;
  alias: string | null;
  status: "ACTIVE" | "STOPPED" | "FAILED";
  error_message: string | null;
  created_at: string;
  updated_at: string;
};

type PredictionRecord = {
  prediction_id: string;
  deployment_id: string;
  model_name: string | null;
  model_version: string | null;
  input_records: Record<string, unknown>[];
  predictions: unknown[] | null;
  prediction_count: number;
  execution_time_ms: number | null;
  status: string;
  error_message: string | null;
  created_at: string;
};

type PredictionResponse = {
  prediction_id: string;
  deployment_id: string;
  model_name: string;
  model_version: string;
  prediction_count: number;
  predictions: unknown[];
  execution_time_ms: number;
};

async function apiRequest<T>(
  path: string,
  options: RequestInit = {}
): Promise<T> {
  const response = await fetch(`${API_URL}${path}`, {
    cache: "no-store",
    ...options,
    headers: {
      ...(options.body ? { "Content-Type": "application/json" } : {}),
      ...options.headers,
    },
  });

  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(
      body?.detail || `Request failed (${response.status})`
    );
  }

  if (response.status === 204) {
    return undefined as T;
  }

  return response.json() as Promise<T>;
}

const panelStyle: React.CSSProperties = {
  background: "linear-gradient(145deg, #0d1522, #0a101a)",
  border: "1px solid #1e293b",
  borderRadius: 12,
  padding: 20,
};

const inputStyle: React.CSSProperties = {
  width: "100%",
  background: "#080e18",
  color: "#e2e8f0",
  border: "1px solid #263449",
  borderRadius: 7,
  padding: "10px 12px",
  fontSize: 12,
  outline: "none",
};

const buttonStyle: React.CSSProperties = {
  background: "#123344",
  color: "#67e8f9",
  border: "1px solid #155e75",
  borderRadius: 7,
  padding: "9px 13px",
  fontSize: 11,
  fontWeight: 700,
  cursor: "pointer",
};

function StatusBadge({ status }: { status: string }) {
  const colors: Record<string, { color: string; background: string }> = {
    ACTIVE: { color: "#4ade80", background: "#123323" },
    STOPPED: { color: "#94a3b8", background: "#1e293b" },
    FAILED: { color: "#f87171", background: "#3b171d" },
    SUCCEEDED: { color: "#4ade80", background: "#123323" },
    PENDING: { color: "#fbbf24", background: "#3b2c13" },
  };

  const style = colors[status] || {
    color: "#cbd5e1",
    background: "#1e293b",
  };

  return (
    <span
      style={{
        color: style.color,
        background: style.background,
        padding: "4px 8px",
        borderRadius: 20,
        fontSize: 9,
        fontWeight: 800,
        letterSpacing: 0.5,
      }}
    >
      {status}
    </span>
  );
}

function formatDate(value: string) {
  if (!value) return "—";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
}

export default function DeploymentManager() {
  const [models, setModels] = useState<RegisteredModel[]>([]);
  const [modelDetails, setModelDetails] = useState<ModelDetails | null>(null);
  const [deployments, setDeployments] = useState<Deployment[]>([]);
  const [history, setHistory] = useState<PredictionRecord[]>([]);

  const [selectedModel, setSelectedModel] = useState("");
  const [selectedVersion, setSelectedVersion] = useState("");
  const [deploymentName, setDeploymentName] = useState("");
  const [selectedAlias, setSelectedAlias] = useState("");
  const [selectedDeployment, setSelectedDeployment] = useState("");

  const [predictionInput, setPredictionInput] = useState(
    '[\n  {\n    "feature_1": 1.0,\n    "feature_2": 2.0\n  }\n]'
  );
  const [predictionResult, setPredictionResult] =
    useState<PredictionResponse | null>(null);

  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");

  const readyVersions = useMemo(
    () =>
      (modelDetails?.versions || []).filter(
        (version) => version.status === "READY"
      ),
    [modelDetails]
  );

  const activeCount = deployments.filter(
    (deployment) => deployment.status === "ACTIVE"
  ).length;

  const loadData = useCallback(async () => {
    setError("");

    try {
      const [modelData, deploymentData, historyData] = await Promise.all([
        apiRequest<RegisteredModel[]>(
          "/api/ai/model-studio/mlflow/models"
        ),
        apiRequest<Deployment[]>(
          "/api/ai/model-studio/deployments/"
        ),
        apiRequest<{ items: PredictionRecord[] }>(
          "/api/ai/model-studio/predictions/?limit=50"
        ),
      ]);

      setModels(modelData);
      setDeployments(deploymentData);
      setHistory(historyData.items || []);

      if (!selectedModel && modelData.length > 0) {
        setSelectedModel(modelData[0].name);
      }

      if (
        selectedDeployment &&
        !deploymentData.some(
          (deployment) =>
            deployment.deployment_id === selectedDeployment
        )
      ) {
        setSelectedDeployment("");
      }
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Unable to load deployment data."
      );
    } finally {
      setLoading(false);
    }
  }, [selectedModel, selectedDeployment]);

  useEffect(() => {
    void loadData();
  }, [loadData]);

  useEffect(() => {
    if (!selectedModel) {
      setModelDetails(null);
      setSelectedVersion("");
      return;
    }

    let cancelled = false;

    async function loadModelDetails() {
      setModelDetails(null);
      setSelectedVersion("");

      try {
        const details = await apiRequest<ModelDetails>(
          `/api/ai/model-studio/mlflow/models/${encodeURIComponent(
            selectedModel
          )}/details`
        );

        if (!cancelled) {
          setModelDetails(details);

          const ready = details.versions.filter(
            (version) => version.status === "READY"
          );

          if (ready.length > 0) {
            setSelectedVersion(ready[0].version);
          }
        }
      } catch (err) {
        if (!cancelled) {
          setError(
            err instanceof Error
              ? err.message
              : "Unable to load model versions."
          );
        }
      }
    }

    void loadModelDetails();

    return () => {
      cancelled = true;
    };
  }, [selectedModel]);

  const runAction = async (
    key: string,
    action: () => Promise<void>,
    successMessage: string
  ) => {
    setBusy(key);
    setError("");
    setMessage("");
    setPredictionResult(null);

    try {
      await action();
      setMessage(successMessage);
      await loadData();
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "The operation failed."
      );
    } finally {
      setBusy("");
    }
  };

  const createDeployment = async () => {
    if (!selectedModel || !selectedVersion) {
      setError("Select a registered model and READY version.");
      return;
    }

    await runAction(
      "create",
      async () => {
        await apiRequest<Deployment>(
          "/api/ai/model-studio/deployments/",
          {
            method: "POST",
            body: JSON.stringify({
              model_name: selectedModel,
              model_version: selectedVersion,
              deployment_name: deploymentName.trim() || null,
              alias: selectedAlias || null,
            }),
          }
        );

        setDeploymentName("");
        setSelectedAlias("");
      },
      "Deployment registered successfully. It is currently STOPPED."
    );
  };

  const activateDeployment = (id: string) =>
    runAction(
      `activate-${id}`,
      async () => {
        await apiRequest(
          `/api/ai/model-studio/deployments/${id}/activate`,
          { method: "POST" }
        );
      },
      "Deployment activated successfully."
    );

  const stopDeployment = (id: string) =>
    runAction(
      `stop-${id}`,
      async () => {
        await apiRequest(
          `/api/ai/model-studio/deployments/${id}/stop`,
          { method: "POST" }
        );
      },
      "Deployment stopped successfully."
    );

  const deleteDeployment = (id: string) => {
    if (!window.confirm("Delete this deployment? This cannot be undone.")) {
      return;
    }

    return runAction(
      `delete-${id}`,
      async () => {
        await apiRequest(
          `/api/ai/model-studio/deployments/${id}`,
          { method: "DELETE" }
        );
      },
      "Deployment deleted successfully."
    );
  };

  const runPrediction = async () => {
    if (!selectedDeployment) {
      setError("Select an active deployment first.");
      return;
    }

    let records: Record<string, unknown>[];

    try {
      const parsed: unknown = JSON.parse(predictionInput);

      if (!Array.isArray(parsed) || parsed.length === 0) {
        throw new Error("Input must be a non-empty JSON array of records.");
      }

      if (
        !parsed.every(
          (item) =>
            typeof item === "object" &&
            item !== null &&
            !Array.isArray(item)
        )
      ) {
        throw new Error("Every array item must be a JSON object.");
      }

      records = parsed as Record<string, unknown>[];
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Invalid prediction JSON."
      );
      return;
    }

    await runAction(
      "predict",
      async () => {
        const result = await apiRequest<PredictionResponse>(
          `/api/ai/model-studio/deployments/${selectedDeployment}/predict`,
          {
            method: "POST",
            body: JSON.stringify({ records }),
          }
        );

        setPredictionResult(result);
      },
      "Prediction completed successfully."
    );
  };

  const selectedDeploymentData = deployments.find(
    (deployment) => deployment.deployment_id === selectedDeployment
  );

  return (
    <section
      style={{
        margin: "28px 0 50px",
        padding: "0 24px",
        boxSizing: "border-box",
        color: "#e2e8f0",
        fontFamily: "inherit",
      }}
    >
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          flexWrap: "wrap",
          gap: 12,
          marginBottom: 18,
        }}
      >
        <div>
          <div
            style={{
              color: "#22d3ee",
              fontSize: 10,
              fontWeight: 800,
              letterSpacing: 2,
              marginBottom: 7,
            }}
          >
            MODEL STUDIO / PRODUCTION RUNTIME
          </div>
          <h2 style={{ fontSize: 21, fontWeight: 800, margin: 0 }}>
            Deployment Management
          </h2>
          <p style={{ color: "#8493a8", fontSize: 11, marginTop: 7 }}>
            Deploy registered MLflow models, run predictions and inspect
            inference history.
          </p>
        </div>

        <button
          style={buttonStyle}
          onClick={() => void loadData()}
          disabled={loading || !!busy}
        >
          {loading ? "Loading..." : "↻ Refresh"}
        </button>
      </div>

      {error && (
        <div
          role="alert"
          style={{
            background: "#351820",
            border: "1px solid #7f1d2d",
            color: "#fca5a5",
            borderRadius: 8,
            padding: 12,
            fontSize: 11,
            marginBottom: 14,
          }}
        >
          {error}
        </div>
      )}

      {message && (
        <div
          role="status"
          style={{
            background: "#102d27",
            border: "1px solid #166534",
            color: "#86efac",
            borderRadius: 8,
            padding: 12,
            fontSize: 11,
            marginBottom: 14,
          }}
        >
          {message}
        </div>
      )}

      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))",
          gap: 12,
          marginBottom: 18,
        }}
      >
        {[
          { label: "REGISTERED DEPLOYMENTS", value: deployments.length },
          { label: "ACTIVE DEPLOYMENTS", value: activeCount },
          { label: "REGISTERED MODELS", value: models.length },
          { label: "RECENT PREDICTIONS", value: history.length },
        ].map((metric) => (
          <div key={metric.label} style={panelStyle}>
            <div
              style={{
                color: "#8191a7",
                fontSize: 9,
                fontWeight: 700,
                letterSpacing: 1,
              }}
            >
              {metric.label}
            </div>
            <div
              style={{
                color: "#67e8f9",
                fontSize: 25,
                fontWeight: 800,
                marginTop: 9,
              }}
            >
              {metric.value}
            </div>
          </div>
        ))}
      </div>

      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 340px), 1fr))",
          gap: 16,
          marginBottom: 18,
        }}
      >
        <div style={panelStyle}>
          <h3 style={{ fontSize: 14, margin: "0 0 6px" }}>
            Register a Deployment
          </h3>
          <p style={{ color: "#8493a8", fontSize: 10, marginBottom: 16 }}>
            Choose a registered model version that has completed MLflow
            registration.
          </p>

          <label style={labelStyle}>REGISTERED MODEL</label>
          <select
            style={inputStyle}
            value={selectedModel}
            onChange={(event) => setSelectedModel(event.target.value)}
          >
            <option value="">Select a model</option>
            {models.map((model) => (
              <option key={model.name} value={model.name}>
                {model.name}
              </option>
            ))}
          </select>

          <label style={labelStyle}>READY MODEL VERSION</label>
          <select
            style={inputStyle}
            value={selectedVersion}
            onChange={(event) => setSelectedVersion(event.target.value)}
            disabled={!readyVersions.length}
          >
            <option value="">Select a READY version</option>
            {readyVersions.map((version) => (
              <option key={version.version} value={version.version}>
                Version {version.version}
                {version.aliases?.length
                  ? ` · ${version.aliases.join(", ")}`
                  : ""}
              </option>
            ))}
          </select>

          <label style={labelStyle}>DEPLOYMENT NAME (OPTIONAL)</label>
          <input
            style={inputStyle}
            value={deploymentName}
            onChange={(event) => setDeploymentName(event.target.value)}
            placeholder="e.g. customer-churn-production"
            maxLength={250}
          />

          <label style={labelStyle}>MLFLOW ALIAS (OPTIONAL)</label>
          <select
            style={inputStyle}
            value={selectedAlias}
            onChange={(event) => setSelectedAlias(event.target.value)}
          >
            <option value="">No alias</option>
            {(["candidate", "champion"] as const).map((alias) => (
              <option
                key={alias}
                value={alias}
                disabled={
                  modelDetails?.aliases?.[alias] !== selectedVersion
                }
              >
                {alias}
                {modelDetails?.aliases?.[alias]
                  ? ` · version ${modelDetails.aliases[alias]}`
                  : " · not assigned"}
              </option>
            ))}
          </select>

          <div
            style={{
              color: "#64748b",
              fontSize: 10,
              margin: "12px 0",
            }}
          >
            {readyVersions.length
              ? `${readyVersions.length} READY version(s) available.`
              : selectedModel
                ? "No READY versions are available for this model."
                : "Select a model to inspect its versions."}
          </div>

          <button
            style={{
              ...buttonStyle,
              width: "100%",
              opacity: !selectedModel || !selectedVersion || !!busy ? 0.5 : 1,
            }}
            onClick={() => void createDeployment()}
            disabled={!selectedModel || !selectedVersion || !!busy}
          >
            {busy === "create" ? "Registering..." : "+ Register Deployment"}
          </button>
        </div>

        <div style={panelStyle}>
          <h3 style={{ fontSize: 14, margin: "0 0 6px" }}>
            Deployment Runtime
          </h3>
          <p style={{ color: "#8493a8", fontSize: 10, marginBottom: 16 }}>
            Loaded models are managed by the local backend runtime.
          </p>

          {deployments.length === 0 ? (
            <div style={emptyStyle}>
              No deployments registered yet.
            </div>
          ) : (
            <div style={{ display: "grid", gap: 10 }}>
              {deployments.map((deployment) => (
                <div
                  key={deployment.deployment_id}
                  style={{
                    background: "#080e18",
                    border: "1px solid #243247",
                    borderRadius: 8,
                    padding: 12,
                  }}
                >
                  <div
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      gap: 8,
                      flexWrap: "wrap",
                    }}
                  >
                    <strong style={{ fontSize: 12 }}>
                      {deployment.deployment_name}
                    </strong>
                    <StatusBadge status={deployment.status} />
                  </div>

                  <div
                    style={{
                      color: "#94a3b8",
                      fontSize: 10,
                      marginTop: 7,
                    }}
                  >
                    {deployment.model_name} · Version{" "}
                    {deployment.model_version}
                    {deployment.alias ? ` · ${deployment.alias}` : ""}
                  </div>

                  {deployment.error_message && (
                    <div
                      style={{
                        color: "#fca5a5",
                        fontSize: 10,
                        marginTop: 8,
                        overflowWrap: "anywhere",
                      }}
                    >
                      {deployment.error_message}
                    </div>
                  )}

                  <div
                    style={{
                      display: "flex",
                      gap: 7,
                      flexWrap: "wrap",
                      marginTop: 11,
                    }}
                  >
                    {deployment.status !== "ACTIVE" ? (
                      <button
                        style={buttonStyle}
                        disabled={!!busy}
                        onClick={() =>
                          void activateDeployment(deployment.deployment_id)
                        }
                      >
                        {busy === `activate-${deployment.deployment_id}`
                          ? "Activating..."
                          : "▶ Activate"}
                      </button>
                    ) : (
                      <button
                        style={{
                          ...buttonStyle,
                          color: "#fbbf24",
                          borderColor: "#854d0e",
                          background: "#352710",
                        }}
                        disabled={!!busy}
                        onClick={() =>
                          void stopDeployment(deployment.deployment_id)
                        }
                      >
                        {busy === `stop-${deployment.deployment_id}`
                          ? "Stopping..."
                          : "■ Stop"}
                      </button>
                    )}

                    <button
                      style={{
                        ...buttonStyle,
                        background: "#172033",
                        color: "#cbd5e1",
                        borderColor: "#334155",
                      }}
                      disabled={!!busy}
                      onClick={() =>
                        setSelectedDeployment(deployment.deployment_id)
                      }
                    >
                      Use for prediction
                    </button>

                    <button
                      style={{
                        ...buttonStyle,
                        color: "#fca5a5",
                        background: "#321923",
                        borderColor: "#7f1d2d",
                      }}
                      disabled={!!busy || deployment.status === "ACTIVE"}
                      onClick={() =>
                        void deleteDeployment(deployment.deployment_id)
                      }
                    >
                      Delete
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 340px), 1fr))",
          gap: 16,
          marginBottom: 18,
        }}
      >
        <div style={panelStyle}>
          <h3 style={{ fontSize: 14, margin: "0 0 6px" }}>
            Prediction Console
          </h3>
          <p style={{ color: "#8493a8", fontSize: 10, marginBottom: 14 }}>
            Submit JSON records to an active model deployment.
          </p>

          <label style={labelStyle}>ACTIVE DEPLOYMENT</label>
          <select
            style={inputStyle}
            value={selectedDeployment}
            onChange={(event) => setSelectedDeployment(event.target.value)}
          >
            <option value="">Select an active deployment</option>
            {deployments
              .filter((deployment) => deployment.status === "ACTIVE")
              .map((deployment) => (
                <option
                  key={deployment.deployment_id}
                  value={deployment.deployment_id}
                >
                  {deployment.deployment_name} · v{deployment.model_version}
                </option>
              ))}
          </select>

          <label style={labelStyle}>INPUT RECORDS (JSON ARRAY)</label>
          <textarea
            style={{
              ...inputStyle,
              minHeight: 155,
              resize: "vertical",
              fontFamily: "Consolas, monospace",
              lineHeight: 1.6,
            }}
            value={predictionInput}
            onChange={(event) => setPredictionInput(event.target.value)}
            spellCheck={false}
          />

          <button
            style={{
              ...buttonStyle,
              width: "100%",
              marginTop: 10,
              opacity: !selectedDeployment || !!busy ? 0.5 : 1,
            }}
            disabled={!selectedDeployment || !!busy}
            onClick={() => void runPrediction()}
          >
            {busy === "predict" ? "Running inference..." : "▶ Run Prediction"}
          </button>

          {selectedDeploymentData && (
            <div style={{ color: "#64748b", fontSize: 10, marginTop: 10 }}>
              Target: {selectedDeploymentData.model_name} · Version{" "}
              {selectedDeploymentData.model_version}
            </div>
          )}
        </div>

        <div style={panelStyle}>
          <h3 style={{ fontSize: 14, margin: "0 0 6px" }}>
            Prediction Result
          </h3>
          <p style={{ color: "#8493a8", fontSize: 10, marginBottom: 14 }}>
            The response returned by the deployed model.
          </p>

          {predictionResult ? (
            <>
              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  flexWrap: "wrap",
                  gap: 8,
                  marginBottom: 12,
                }}
              >
                <StatusBadge status="SUCCEEDED" />
                <span style={{ color: "#94a3b8", fontSize: 10 }}>
                  {predictionResult.execution_time_ms.toFixed(2)} ms
                </span>
              </div>
              <div style={resultMetricStyle}>
                <span>Model</span>
                <strong>{predictionResult.model_name}</strong>
              </div>
              <div style={resultMetricStyle}>
                <span>Version</span>
                <strong>{predictionResult.model_version}</strong>
              </div>
              <div style={resultMetricStyle}>
                <span>Records</span>
                <strong>{predictionResult.prediction_count}</strong>
              </div>
              <pre style={resultPreStyle}>
                {JSON.stringify(predictionResult.predictions, null, 2)}
              </pre>
            </>
          ) : (
            <div style={emptyStyle}>
              Prediction results will appear here after inference.
            </div>
          )}
        </div>
      </div>

      <div style={panelStyle}>
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            gap: 10,
            flexWrap: "wrap",
            marginBottom: 14,
          }}
        >
          <div>
            <h3 style={{ fontSize: 14, margin: 0 }}>
              Prediction History
            </h3>
            <p style={{ color: "#8493a8", fontSize: 10, marginTop: 5 }}>
              Latest 50 persisted inference attempts.
            </p>
          </div>
          <span style={{ color: "#64748b", fontSize: 10 }}>
            {history.length} record(s)
          </span>
        </div>

        {history.length === 0 ? (
          <div style={emptyStyle}>No prediction history available.</div>
        ) : (
          <div style={{ overflowX: "auto" }}>
            <table
              style={{
                width: "100%",
                borderCollapse: "collapse",
                fontSize: 10,
                minWidth: 650,
              }}
            >
              <thead>
                <tr style={{ color: "#8191a7", textAlign: "left" }}>
                  {[
                    "PREDICTION",
                    "MODEL",
                    "RECORDS",
                    "EXECUTION",
                    "STATUS",
                    "CREATED",
                  ].map((heading) => (
                    <th
                      key={heading}
                      style={{
                        padding: "10px 9px",
                        borderBottom: "1px solid #263449",
                        fontWeight: 700,
                      }}
                    >
                      {heading}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {history.map((record) => (
                  <tr key={record.prediction_id}>
                    <td style={tableCellStyle}>
                      <span title={record.prediction_id}>
                        {record.prediction_id.slice(0, 12)}…
                      </span>
                    </td>
                    <td style={tableCellStyle}>
                      {record.model_name || "—"} · v
                      {record.model_version || "—"}
                    </td>
                    <td style={tableCellStyle}>
                      {record.prediction_count}
                    </td>
                    <td style={tableCellStyle}>
                      {record.execution_time_ms == null
                        ? "—"
                        : `${record.execution_time_ms.toFixed(2)} ms`}
                    </td>
                    <td style={tableCellStyle}>
                      <StatusBadge status={record.status} />
                    </td>
                    <td style={tableCellStyle}>
                      {formatDate(record.created_at)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </section>
  );
}

const labelStyle: React.CSSProperties = {
  display: "block",
  color: "#8191a7",
  fontSize: 9,
  fontWeight: 700,
  letterSpacing: 0.8,
  margin: "14px 0 6px",
};

const emptyStyle: React.CSSProperties = {
  color: "#64748b",
  background: "#080e18",
  border: "1px dashed #263449",
  borderRadius: 8,
  padding: 22,
  textAlign: "center",
  fontSize: 11,
};

const resultMetricStyle: React.CSSProperties = {
  display: "flex",
  justifyContent: "space-between",
  gap: 10,
  color: "#94a3b8",
  fontSize: 10,
  padding: "7px 0",
  borderBottom: "1px solid #1e293b",
};

const resultPreStyle: React.CSSProperties = {
  background: "#080e18",
  color: "#a5f3fc",
  border: "1px solid #263449",
  borderRadius: 7,
  padding: 12,
  fontSize: 10,
  lineHeight: 1.6,
  overflowX: "auto",
  maxHeight: 260,
  marginTop: 12,
};

const tableCellStyle: React.CSSProperties = {
  color: "#cbd5e1",
  padding: "11px 9px",
  borderBottom: "1px solid #1e293b",
  verticalAlign: "middle",
};
