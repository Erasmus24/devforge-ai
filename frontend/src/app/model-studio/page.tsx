"use client";

import {
  useCallback,
  useEffect,
  useMemo,
  useState,
  type ChangeEvent,
  type DragEvent,
} from "react";

import {
  ReactFlow,
  ReactFlowProvider,
  Background,
  Controls,
  MiniMap,
  Handle,
  Position,
  addEdge,
  useNodesState,
  useEdgesState,
  useReactFlow,
  type Node,
  type Edge,
  type Connection,
  type NodeProps,
} from "@xyflow/react";

import "@xyflow/react/dist/style.css";

import DeploymentManager from "./DeploymentManager";

const API_URL =
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

const STORAGE_KEY = "devforge-model-studio-pipeline-v1";

type MLNodeData = {
  label: string;
  description: string;
  category: string;
  icon: string;
  color: string;
  config: Record<string, string>;
  executionStatus?: "completed" | "failed" | "skipped";
};

type MLNode = Node<MLNodeData, "mlNode">;

type NodeTemplate = {
  type: string;
  label: string;
  description: string;
  category: string;
  icon: string;
  color: string;
  config: Record<string, string>;
};

type ColumnProfile = {
  name: string;
  data_type: string;
  total_values: number;
  non_null_values: number;
  missing_values: number;
  missing_percentage: number;
  unique_values: number;
  sample_values: string[];
  statistics?: {
    mean: number | null;
    median: number | null;
    minimum: number | null;
    maximum: number | null;
    standard_deviation: number | null;
  } | null;
};

type DatasetProfile = {
  row_count: number;
  column_count: number;
  duplicate_rows: number;
  memory_usage_bytes: number;
  columns: ColumnProfile[];
};

type Dataset = {
  dataset_id: string;
  filename: string;
  created_at: string;
  file_size_bytes: number;
  profile: DatasetProfile;
};

type DatasetPreview = {
  columns: string[];
  rows: Record<string, unknown>[];
  returned_rows: number;
  total_rows: number;
};

type DatasetDetails = Dataset & {
  preview: DatasetPreview;
};

type PreprocessingOperation =
  | "handle_missing"
  | "remove_duplicates"
  | "encode_features"
  | "scale_features"
  | "train_test_split";

type PreprocessingResult = {
  source_dataset_id: string;
  dataset_id: string;
  operation: string;
  filename: string;
  created_at: string;
  profile: DatasetProfile;
  preview: DatasetPreview;
  message: string;
};

type DatasetSplitResult = {
  source_dataset_id: string;
  train_dataset_id: string;
  test_dataset_id: string;
  operation: "train_test_split";
  train_rows: number;
  test_rows: number;
  created_at: string;
  message: string;
};

type ExecutionResult =
  | {
      kind: "preprocessing";
      data: PreprocessingResult;
    }
  | {
      kind: "split";
      data: DatasetSplitResult;
    };

type PipelineNodeExecutionResult = {
  node_id: string;
  node_type: string;
  label: string;
  status: "completed" | "failed" | "skipped";
  message: string;
  details: Record<string, unknown>;
  started_at: string | null;
  completed_at: string | null;
};

type PipelineExecutionResponse = {
  execution_id: string;
  status: "completed" | "failed";
  dataset_id: string;
  execution_order: string[];
  node_results: PipelineNodeExecutionResult[];
  logs: string[];
  model: Record<string, unknown> | null;
  metrics: Record<string, unknown>;
  started_at: string;
  completed_at: string;
  message: string;
};

/*
 * Maps React Flow node ID prefixes to backend operations.
 *
 * This mapping also supports pipelines saved before the
 * operation configuration property was introduced.
 */
const PREPROCESSING_OPERATIONS: Record<
  string,
  PreprocessingOperation
> = {
  missing: "handle_missing",
  duplicates: "remove_duplicates",
  encoding: "encode_features",
  scaling: "scale_features",
  split: "train_test_split",
};

/*
 * Resolve the operation using the saved config first.
 * If it is missing, fall back to the node ID prefix.
 */
function getPreprocessingOperation(
  node: MLNode | null
): PreprocessingOperation | undefined {
  if (!node) return undefined;

  const configuredOperation = node.data.config.operation;

  const validOperations: PreprocessingOperation[] = [
    "handle_missing",
    "remove_duplicates",
    "encode_features",
    "scale_features",
    "train_test_split",
  ];

  if (
    configuredOperation &&
    validOperations.includes(
      configuredOperation as PreprocessingOperation
    )
  ) {
    return configuredOperation as PreprocessingOperation;
  }

  const nodeType = node.id.split("-")[0];

  return PREPROCESSING_OPERATIONS[nodeType];
}

const nodeTemplates: NodeTemplate[] = [
  {
    type: "dataset",
    label: "CSV Dataset",
    description: "Load a CSV dataset",
    category: "Data",
    icon: "\u{1F4C1}",
    color: "#0891b2",
    config: { filename: "dataset.csv" },
  },
  {
    type: "preview",
    label: "Data Preview",
    description: "Inspect dataset rows and columns",
    category: "Data",
    icon: "\u{1F441}\uFE0F",
    color: "#0891b2",
    config: { rows: "10" },
  },
  {
    type: "profiler",
    label: "Data Profiler",
    description: "Analyse dataset quality",
    category: "Data",
    icon: "\u{1F4CA}",
    color: "#0891b2",
    config: { include_statistics: "true" },
  },
  {
    type: "missing",
    label: "Handle Missing Values",
    description: "Treat missing data",
    category: "Preparation",
    icon: "\u{1F9F9}",
    color: "#7c3aed",
    config: {
      operation: "handle_missing",
      strategy: "mean",
      columns: "",
    },
  },
  {
    type: "duplicates",
    label: "Remove Duplicates",
    description: "Remove duplicate records",
    category: "Preparation",
    icon: "\u2702\uFE0F",
    color: "#7c3aed",
    config: {
      operation: "remove_duplicates",
      columns: "",
    },
  },
  {
    type: "encoding",
    label: "Encode Features",
    description: "Convert categorical features",
    category: "Preparation",
    icon: "\u{1F524}",
    color: "#7c3aed",
    config: {
      operation: "encode_features",
      strategy: "one_hot",
      columns: "",
    },
  },
  {
    type: "scaling",
    label: "Scale Features",
    description: "Scale numerical features",
    category: "Preparation",
    icon: "\u2696\uFE0F",
    color: "#7c3aed",
    config: {
      operation: "scale_features",
      strategy: "standard",
      columns: "",
    },
  },
  {
    type: "split",
    label: "Train/Test Split",
    description: "Split data for training",
    category: "Splitting",
    icon: "\u{1F500}",
    color: "#ca8a04",
    config: {
      operation: "train_test_split",
      test_size: "0.2",
      random_state: "42",
    },
  },
  {
    type: "classification",
    label: "Classification",
    description: "Classification model",
    category: "Models",
    icon: "\u{1F3AF}",
    color: "#059669",
    config: { algorithm: "random_forest", target_column: "" },
  },
  {
    type: "regression",
    label: "Regression",
    description: "Regression model",
    category: "Models",
    icon: "\u{1F4C8}",
    color: "#059669",
    config: { algorithm: "random_forest", target_column: "" },
  },
  {
    type: "clustering",
    label: "Clustering",
    description: "Unsupervised learning model",
    category: "Models",
    icon: "\u{1F9E9}",
    color: "#059669",
    config: { algorithm: "kmeans", clusters: "3" },
  },
  {
    type: "trainer",
    label: "Model Trainer",
    description: "Train the selected model",
    category: "Training",
    icon: "\u2699\uFE0F",
    color: "#2563eb",
    config: { epochs: "100", random_state: "42", target_column: "" },
  },
  {
    type: "tuning",
    label: "Hyperparameter Tuning",
    description: "Search for better parameters",
    category: "Training",
    icon: "\u{1F39B}\uFE0F",
    color: "#2563eb",
    config: { cv: "5", scoring: "accuracy" },
  },
  {
    type: "evaluator",
    label: "Model Evaluator",
    description: "Evaluate model performance",
    category: "Evaluation",
    icon: "\u{1F4CB}",
    color: "#d97706",
    config: { metric: "accuracy" },
  },
  {
    type: "confusion",
    label: "Confusion Matrix",
    description: "Inspect classification results",
    category: "Evaluation",
    icon: "\u{1F9E9}",
    color: "#d97706",
    config: { normalize: "false" },
  },
  {
    type: "save",
    label: "Save Model",
    description: "Save a trained model artifact",
    category: "Output",
    icon: "\u{1F4BE}",
    color: "#db2777",
    config: { model_name: "my-model", format: "joblib" },
  },
  {
    type: "prediction",
    label: "Prediction Output",
    description: "Generate model predictions",
    category: "Output",
    icon: "\u{1F680}",
    color: "#db2777",
    config: { output_format: "json" },
  },
];

const initialNodes: MLNode[] = [
  {
    id: "dataset-1",
    type: "mlNode",
    position: { x: 80, y: 180 },
    data: { ...nodeTemplates[0] },
  },
  {
    id: "profiler-1",
    type: "mlNode",
    position: { x: 340, y: 180 },
    data: { ...nodeTemplates[2] },
  },
  {
    id: "missing-1",
    type: "mlNode",
    position: { x: 600, y: 180 },
    data: {
      ...nodeTemplates[3],
      config: { ...nodeTemplates[3].config },
    },
  },
  {
    id: "split-1",
    type: "mlNode",
    position: { x: 860, y: 180 },
    data: {
      ...nodeTemplates[7],
      config: { ...nodeTemplates[7].config },
    },
  },
  {
    id: "classification-1",
    type: "mlNode",
    position: { x: 1120, y: 180 },
    data: { ...nodeTemplates[8] },
  },
  {
    id: "trainer-1",
    type: "mlNode",
    position: { x: 1380, y: 180 },
    data: { ...nodeTemplates[11] },
  },
  {
    id: "evaluator-1",
    type: "mlNode",
    position: { x: 1640, y: 180 },
    data: { ...nodeTemplates[13] },
  },
  {
    id: "save-1",
    type: "mlNode",
    position: { x: 1900, y: 180 },
    data: { ...nodeTemplates[15] },
  },
];

const initialEdges: Edge[] = [
  { id: "e1", source: "dataset-1", target: "profiler-1", animated: true },
  { id: "e2", source: "profiler-1", target: "missing-1", animated: true },
  { id: "e3", source: "missing-1", target: "split-1", animated: true },
  { id: "e4", source: "split-1", target: "classification-1", animated: true },
  { id: "e5", source: "classification-1", target: "trainer-1", animated: true },
  { id: "e6", source: "trainer-1", target: "evaluator-1", animated: true },
  { id: "e7", source: "evaluator-1", target: "save-1", animated: true },
].map((edge) => ({
  ...edge,
  style: { stroke: "#22d3ee", strokeWidth: 2 },
}));

const secondaryButton: React.CSSProperties = {
  padding: "8px 11px",
  border: "1px solid #334155",
  borderRadius: 6,
  background: "#111a27",
  color: "#cbd5e1",
  fontSize: 10,
  fontWeight: 600,
  cursor: "pointer",
};

const primaryButton: React.CSSProperties = {
  padding: "9px 13px",
  border: "1px solid #0891b2",
  borderRadius: 6,
  background: "#0891b2",
  color: "#ffffff",
  fontSize: 10,
  fontWeight: 700,
  cursor: "pointer",
};

const propertyInput: React.CSSProperties = {
  width: "100%",
  boxSizing: "border-box",
  padding: "9px 10px",
  borderRadius: 6,
  border: "1px solid #263344",
  background: "#080f19",
  color: "#e2e8f0",
  outline: "none",
  fontSize: 11,
};

function ModelNode({ data, selected }: NodeProps<MLNode>) {
  return (
    <div
      style={{
        width: 210,
        borderRadius: 12,
        border: selected ? "1px solid #22d3ee" : "1px solid #263344",
        background: "#111a27",
        boxShadow: selected
          ? "0 0 0 2px rgba(34,211,238,0.12), 0 8px 30px rgba(0,0,0,0.25)"
          : "0 8px 25px rgba(0,0,0,0.2)",
        overflow: "hidden",
        color: "#e2e8f0",
      }}
    >
      <Handle
        type="target"
        position={Position.Left}
        style={{
          width: 10,
          height: 10,
          background: "#22d3ee",
          border: "2px solid #111a27",
        }}
      />

      <div style={{ height: 4, background: data.color }} />

      <div style={{ padding: "13px 14px" }}>
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: 9,
            marginBottom: 8,
          }}
        >
          <span style={{ fontSize: 19 }}>{data.icon}</span>
          <span style={{ fontSize: 13, fontWeight: 700, color: "#f1f5f9" }}>
            {data.label}
          </span>
        </div>

        <div style={{ fontSize: 11, color: "#94a3b8", lineHeight: 1.5 }}>
          {data.description}
        </div>

        <div
          style={{
            display: "inline-block",
            marginTop: 11,
            padding: "3px 7px",
            borderRadius: 5,
            background: `${data.color}20`,
            color: data.color,
            fontSize: 9,
            fontWeight: 700,
            letterSpacing: 0.7,
            textTransform: "uppercase",
          }}
        >
          {data.category}
        </div>

        {data.executionStatus && (
          <div
            style={{
              display: "inline-block",
              marginTop: 8,
              marginLeft: 6,
              padding: "3px 7px",
              borderRadius: 5,
              background:
                data.executionStatus === "completed"
                  ? "rgba(16,185,129,0.14)"
                  : data.executionStatus === "failed"
                    ? "rgba(239,68,68,0.14)"
                    : "rgba(245,158,11,0.14)",
              color:
                data.executionStatus === "completed"
                  ? "#34d399"
                  : data.executionStatus === "failed"
                    ? "#f87171"
                    : "#fbbf24",
              fontSize: 9,
              fontWeight: 700,
              textTransform: "uppercase",
            }}
          >
            {data.executionStatus}
          </div>
        )}
      </div>

      <Handle
        type="source"
        position={Position.Right}
        style={{
          width: 10,
          height: 10,
          background: "#22d3ee",
          border: "2px solid #111a27",
        }}
      />
    </div>
  );
}

const nodeTypes = { mlNode: ModelNode };

function PropertyLabel({ children }: { children: React.ReactNode }) {
  return (
    <div
      style={{
        color: "#94a3b8",
        fontSize: 10,
        textTransform: "capitalize",
        marginBottom: 6,
      }}
    >
      {children}
    </div>
  );
}

function formatBytes(bytes: number) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function displayCell(value: unknown) {
  if (value === null || value === undefined) return "NULL";
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}

/* -------------------------------------------------------------------------- */
/* Dataset Manager                                                            */
/* -------------------------------------------------------------------------- */

function DatasetManager({
  onClose,
  onUseDataset,
}: {
  onClose: () => void;
  onUseDataset: (dataset: Dataset) => void;
}) {
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [selectedDataset, setSelectedDataset] =
    useState<DatasetDetails | null>(null);
  const [loading, setLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const [previewLimit, setPreviewLimit] = useState(20);

  const refreshDatasets = useCallback(async () => {
    setLoading(true);
    setError("");

    try {
      const response = await fetch(
        `${API_URL}/api/ai/model-studio/datasets/`
      );
      const body = await response.json();

      if (!response.ok) {
        throw new Error(body.detail || "Could not load datasets.");
      }

      setDatasets(body.datasets || []);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Could not load datasets."
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshDatasets();
  }, [refreshDatasets]);

  const uploadDataset = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];

    if (!file) return;

    if (!file.name.toLowerCase().endsWith(".csv")) {
      setError("Please select a CSV file.");
      event.target.value = "";
      return;
    }

    if (file.size > 10 * 1024 * 1024) {
      setError("The maximum upload size is 10 MB.");
      event.target.value = "";
      return;
    }

    setUploading(true);
    setError("");
    setMessage("");

    try {
      const formData = new FormData();
      formData.append("file", file);

      const response = await fetch(
        `${API_URL}/api/ai/model-studio/datasets/upload`,
        {
          method: "POST",
          body: formData,
        }
      );

      const body = await response.json();

      if (!response.ok) {
        throw new Error(body.detail || "Dataset upload failed.");
      }

      setMessage(`${body.filename} uploaded successfully.`);
      await refreshDatasets();

      const detailsResponse = await fetch(
        `${API_URL}/api/ai/model-studio/datasets/${body.dataset_id}`
      );

      if (detailsResponse.ok) {
        setSelectedDataset(await detailsResponse.json());
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Dataset upload failed.");
    } finally {
      setUploading(false);
      event.target.value = "";
    }
  };

  const openDataset = async (dataset: Dataset) => {
    setLoading(true);
    setError("");
    setMessage("");

    try {
      const response = await fetch(
        `${API_URL}/api/ai/model-studio/datasets/${dataset.dataset_id}`
      );

      const body = await response.json();

      if (!response.ok) {
        throw new Error(body.detail || "Could not load dataset.");
      }

      setSelectedDataset(body);
      setPreviewLimit(20);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not load dataset.");
    } finally {
      setLoading(false);
    }
  };

  const loadMorePreview = async (limit: number) => {
    if (!selectedDataset) return;

    setLoading(true);

    try {
      const response = await fetch(
        `${API_URL}/api/ai/model-studio/datasets/${selectedDataset.dataset_id}/preview?limit=${limit}`
      );

      const body = await response.json();

      if (!response.ok) {
        throw new Error(body.detail || "Could not load preview.");
      }

      setSelectedDataset({
        ...selectedDataset,
        preview: body,
      });

      setPreviewLimit(limit);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not load preview.");
    } finally {
      setLoading(false);
    }
  };

  const removeDataset = async (dataset: Dataset) => {
    if (!window.confirm(`Delete ${dataset.filename}? This cannot be undone.`)) {
      return;
    }

    setError("");
    setMessage("");

    try {
      const response = await fetch(
        `${API_URL}/api/ai/model-studio/datasets/${dataset.dataset_id}`,
        { method: "DELETE" }
      );

      const body = await response.json();

      if (!response.ok) {
        throw new Error(body.detail || "Dataset deletion failed.");
      }

      if (selectedDataset?.dataset_id === dataset.dataset_id) {
        setSelectedDataset(null);
      }

      setMessage(`${dataset.filename} deleted.`);
      await refreshDatasets();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Dataset deletion failed.");
    }
  };

  return (
    <div
      style={{
        position: "fixed",
        inset: 0,
        zIndex: 1000,
        background: "rgba(0,0,0,0.78)",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        padding: 20,
      }}
    >
      <div
        style={{
          width: "min(1150px, 100%)",
          height: "min(850px, 95vh)",
          background: "#0b111b",
          border: "1px solid #263344",
          borderRadius: 13,
          display: "flex",
          flexDirection: "column",
          overflow: "hidden",
          color: "#e2e8f0",
          boxShadow: "0 25px 80px rgba(0,0,0,0.5)",
        }}
      >
        <header
          style={{
            padding: "17px 21px",
            borderBottom: "1px solid #1e293b",
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 12,
          }}
        >
          <div>
            <div style={{ fontSize: 16, fontWeight: 800 }}>
              Dataset Manager
            </div>
            <div style={{ color: "#64748b", fontSize: 11, marginTop: 4 }}>
              Upload, inspect and manage machine learning datasets
            </div>
          </div>

          <button onClick={onClose} style={secondaryButton}>
            Close
          </button>
        </header>

        <div
          style={{
            display: "flex",
            gap: 10,
            alignItems: "center",
            flexWrap: "wrap",
            padding: "13px 20px",
            borderBottom: "1px solid #1e293b",
          }}
        >
          <label
            style={{
              ...primaryButton,
              display: "inline-flex",
              alignItems: "center",
              gap: 8,
              cursor: uploading ? "wait" : "pointer",
            }}
          >
            {uploading ? "Uploading..." : "+ Upload CSV"}
            <input
              type="file"
              accept=".csv,text/csv"
              disabled={uploading}
              onChange={uploadDataset}
              style={{ display: "none" }}
            />
          </label>

          <button
            onClick={() => void refreshDatasets()}
            disabled={loading}
            style={secondaryButton}
          >
            Refresh datasets
          </button>

          <span style={{ color: "#64748b", fontSize: 10 }}>
            CSV files {"\u00b7"} Maximum 10 MB
          </span>
        </div>

        {(error || message) && (
          <div
            style={{
              margin: "12px 20px 0",
              padding: 10,
              borderRadius: 7,
              border: `1px solid ${error ? "#7f1d1d" : "#14532d"}`,
              background: error
                ? "rgba(127,29,29,0.16)"
                : "rgba(20,83,45,0.16)",
              color: error ? "#fca5a5" : "#86efac",
              fontSize: 11,
            }}
          >
            {error || message}
          </div>
        )}

        <div
          style={{
            flex: 1,
            minHeight: 0,
            display: "grid",
            gridTemplateColumns: "280px minmax(0, 1fr)",
          }}
        >
          <aside
            style={{
              overflowY: "auto",
              borderRight: "1px solid #1e293b",
              padding: 15,
            }}
          >
            <div style={{ fontSize: 11, fontWeight: 700, marginBottom: 13 }}>
              Uploaded datasets ({datasets.length})
            </div>

            {loading && datasets.length === 0 && (
              <div style={{ color: "#64748b", fontSize: 11 }}>
                Loading datasets...
              </div>
            )}

            {!loading && datasets.length === 0 && (
              <div
                style={{
                  padding: 15,
                  border: "1px dashed #334155",
                  borderRadius: 8,
                  color: "#64748b",
                  fontSize: 11,
                  lineHeight: 1.6,
                }}
              >
                No datasets uploaded yet. Upload a CSV file to get started.
              </div>
            )}

            <div style={{ display: "grid", gap: 8 }}>
              {datasets.map((dataset) => (
                <div
                  key={dataset.dataset_id}
                  style={{
                    padding: 11,
                    border: `1px solid ${
                      selectedDataset?.dataset_id === dataset.dataset_id
                        ? "#0891b2"
                        : "#263344"
                    }`,
                    borderRadius: 8,
                    background:
                      selectedDataset?.dataset_id === dataset.dataset_id
                        ? "rgba(8,145,178,0.1)"
                        : "#101925",
                  }}
                >
                  <button
                    onClick={() => void openDataset(dataset)}
                    style={{
                      width: "100%",
                      textAlign: "left",
                      background: "transparent",
                      border: 0,
                      padding: 0,
                      color: "#e2e8f0",
                      cursor: "pointer",
                    }}
                  >
                    <div
                      style={{
                        fontSize: 11,
                        fontWeight: 700,
                        overflowWrap: "anywhere",
                      }}
                    >
                      ðŸ“„ {dataset.filename}
                    </div>
                    <div
                      style={{ color: "#64748b", fontSize: 10, marginTop: 7 }}
                    >
                      {dataset.profile.row_count.toLocaleString()} rows {"\u00b7"}{" "}
                      {dataset.profile.column_count} columns
                    </div>
                    <div
                      style={{ color: "#64748b", fontSize: 9, marginTop: 4 }}
                    >
                      {formatBytes(dataset.file_size_bytes)}
                    </div>
                  </button>

                  <div style={{ display: "flex", gap: 7, marginTop: 10 }}>
                    <button
                      onClick={() => onUseDataset(dataset)}
                      style={{
                        ...secondaryButton,
                        flex: 1,
                        color: "#67e8f9",
                        borderColor: "#155e75",
                      }}
                    >
                      Use in pipeline
                    </button>
                    <button
                      onClick={() => void removeDataset(dataset)}
                      style={{
                        ...secondaryButton,
                        color: "#f87171",
                        borderColor: "#7f1d1d",
                      }}
                    >
                      Delete
                    </button>
                  </div>
                </div>
              ))}
            </div>
          </aside>

          <main style={{ minWidth: 0, overflowY: "auto", padding: 20 }}>
            {!selectedDataset ? (
              <div
                style={{
                  minHeight: 300,
                  display: "grid",
                  placeItems: "center",
                  textAlign: "center",
                  color: "#64748b",
                  fontSize: 12,
                }}
              >
                Select a dataset to inspect its profile and preview.
              </div>
            ) : (
              <>
                <div style={{ marginBottom: 18 }}>
                  <div style={{ fontSize: 17, fontWeight: 800 }}>
                    {selectedDataset.filename}
                  </div>
                  <div
                    style={{ fontSize: 10, color: "#64748b", marginTop: 5 }}
                  >
                    Dataset ID: {selectedDataset.dataset_id}
                  </div>
                </div>

                <div
                  style={{
                    display: "grid",
                    gridTemplateColumns:
                      "repeat(auto-fit, minmax(120px, 1fr))",
                    gap: 10,
                    marginBottom: 22,
                  }}
                >
                  {[
                    {
                      label: "Total rows",
                      value: selectedDataset.profile.row_count,
                    },
                    {
                      label: "Columns",
                      value: selectedDataset.profile.column_count,
                    },
                    {
                      label: "Duplicate rows",
                      value: selectedDataset.profile.duplicate_rows,
                    },
                    {
                      label: "Missing values",
                      value: selectedDataset.profile.columns.reduce(
                        (sum, column) => sum + column.missing_values,
                        0
                      ),
                    },
                  ].map((metric) => (
                    <div
                      key={metric.label}
                      style={{
                        padding: 13,
                        background: "#111a27",
                        border: "1px solid #263344",
                        borderRadius: 8,
                      }}
                    >
                      <div style={{ color: "#64748b", fontSize: 10 }}>
                        {metric.label}
                      </div>
                      <div
                        style={{
                          fontSize: 22,
                          fontWeight: 800,
                          marginTop: 7,
                        }}
                      >
                        {metric.value.toLocaleString()}
                      </div>
                    </div>
                  ))}
                </div>

                <div
                  style={{ fontSize: 13, fontWeight: 700, marginBottom: 10 }}
                >
                  Column profiling
                </div>

                <div style={{ overflowX: "auto", marginBottom: 25 }}>
                  <table
                    style={{
                      width: "100%",
                      borderCollapse: "collapse",
                      fontSize: 10,
                      textAlign: "left",
                    }}
                  >
                    <thead>
                      <tr style={{ background: "#111a27", color: "#94a3b8" }}>
                        {[
                          "Column",
                          "Type",
                          "Missing",
                          "Missing %",
                          "Unique",
                        ].map((heading) => (
                          <th
                            key={heading}
                            style={{
                              padding: 10,
                              borderBottom: "1px solid #263344",
                            }}
                          >
                            {heading}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {selectedDataset.profile.columns.map((column) => (
                        <tr key={column.name}>
                          <td
                            style={{
                              padding: 10,
                              borderBottom: "1px solid #1e293b",
                              fontWeight: 600,
                            }}
                          >
                            {column.name}
                          </td>
                          <td
                            style={{
                              padding: 10,
                              borderBottom: "1px solid #1e293b",
                              color: "#94a3b8",
                            }}
                          >
                            {column.data_type}
                          </td>
                          <td
                            style={{
                              padding: 10,
                              borderBottom: "1px solid #1e293b",
                              color: column.missing_values
                                ? "#fbbf24"
                                : "#34d399",
                            }}
                          >
                            {column.missing_values}
                          </td>
                          <td
                            style={{
                              padding: 10,
                              borderBottom: "1px solid #1e293b",
                            }}
                          >
                            {column.missing_percentage}%
                          </td>
                          <td
                            style={{
                              padding: 10,
                              borderBottom: "1px solid #1e293b",
                            }}
                          >
                            {column.unique_values}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                <div
                  style={{ fontSize: 13, fontWeight: 700, marginBottom: 10 }}
                >
                  Numeric statistics
                </div>

                <div style={{ display: "grid", gap: 9, marginBottom: 25 }}>
                  {selectedDataset.profile.columns
                    .filter((column) => column.statistics)
                    .map((column) => (
                      <div
                        key={column.name}
                        style={{
                          padding: 12,
                          background: "#111a27",
                          border: "1px solid #263344",
                          borderRadius: 8,
                        }}
                      >
                        <div
                          style={{
                            fontWeight: 700,
                            fontSize: 11,
                            marginBottom: 9,
                          }}
                        >
                          {column.name}
                        </div>
                        <div
                          style={{
                            display: "grid",
                            gridTemplateColumns:
                              "repeat(auto-fit, minmax(90px, 1fr))",
                            gap: 9,
                          }}
                        >
                          {Object.entries(column.statistics || {}).map(
                            ([key, value]) => (
                              <div key={key}>
                                <div
                                  style={{ color: "#64748b", fontSize: 9 }}
                                >
                                  {key.replaceAll("_", " ")}
                                </div>
                                <div style={{ fontSize: 11, marginTop: 4 }}>
                                  {value === null
                                    ? "\u2014"
                                    : Number(value).toFixed(2)}
                                </div>
                              </div>
                            )
                          )}
                        </div>
                      </div>
                    ))}
                </div>

                <div
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    gap: 10,
                    flexWrap: "wrap",
                    marginBottom: 10,
                  }}
                >
                  <div style={{ fontSize: 13, fontWeight: 700 }}>
                    Data preview
                  </div>

                  <select
                    value={previewLimit}
                    onChange={(event) =>
                      void loadMorePreview(Number(event.target.value))
                    }
                    style={{ ...propertyInput, width: 110 }}
                  >
                    <option value={10}>10 rows</option>
                    <option value={20}>20 rows</option>
                    <option value={50}>50 rows</option>
                    <option value={100}>100 rows</option>
                  </select>
                </div>

                <div style={{ overflowX: "auto" }}>
                  <table
                    style={{
                      width: "100%",
                      borderCollapse: "collapse",
                      fontSize: 10,
                      textAlign: "left",
                    }}
                  >
                    <thead>
                      <tr style={{ background: "#111a27", color: "#94a3b8" }}>
                        {selectedDataset.preview.columns.map((column) => (
                          <th
                            key={column}
                            style={{
                              padding: 10,
                              borderBottom: "1px solid #263344",
                              whiteSpace: "nowrap",
                            }}
                          >
                            {column}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {selectedDataset.preview.rows.map((row, index) => (
                        <tr key={index}>
                          {selectedDataset.preview.columns.map((column) => {
                            const value = row[column];
                            const missing =
                              value === null || value === undefined;

                            return (
                              <td
                                key={column}
                                style={{
                                  padding: 10,
                                  borderBottom: "1px solid #1e293b",
                                  color: missing ? "#fbbf24" : "#cbd5e1",
                                  whiteSpace: "nowrap",
                                }}
                              >
                                {displayCell(value)}
                              </td>
                            );
                          })}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                <div
                  style={{ color: "#64748b", fontSize: 10, marginTop: 10 }}
                >
                  Showing {selectedDataset.preview.returned_rows} of{" "}
                  {selectedDataset.preview.total_rows} rows.
                </div>

                <button
                  onClick={() => onUseDataset(selectedDataset)}
                  style={{ ...primaryButton, marginTop: 18 }}
                >
                  Attach dataset to pipeline
                </button>
              </>
            )}
          </main>
        </div>
      </div>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* Model Studio Editor                                                        */
/* -------------------------------------------------------------------------- */

function ModelStudioEditor() {
  const [nodes, setNodes, onNodesChange] =
    useNodesState<MLNode>(initialNodes);
  const [edges, setEdges, onEdgesChange] =
    useEdgesState<Edge>(initialEdges);

  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [selectedEdgeId, setSelectedEdgeId] = useState<string | null>(null);
  const [saveMessage, setSaveMessage] = useState("");
  const [search, setSearch] = useState("");
  const [showDatasets, setShowDatasets] = useState(false);
  const [attachedDataset, setAttachedDataset] = useState<Dataset | null>(null);

  const [isExecuting, setIsExecuting] = useState(false);
  const [executionError, setExecutionError] = useState("");
  const [executionResult, setExecutionResult] =
    useState<ExecutionResult | null>(null);

  const [isPipelineExecuting, setIsPipelineExecuting] = useState(false);
  const [pipelineExecutionError, setPipelineExecutionError] = useState("");
  const [pipelineExecution, setPipelineExecution] =
    useState<PipelineExecutionResponse | null>(null);

  const { screenToFlowPosition, fitView } = useReactFlow();

  const selectedNode = useMemo(
    () => nodes.find((node) => node.id === selectedNodeId) ?? null,
    [nodes, selectedNodeId]
  );

  const selectedEdge = useMemo(
    () => edges.find((edge) => edge.id === selectedEdgeId) ?? null,
    [edges, selectedEdgeId]
  );

  const visibleEdges = useMemo(
    () =>
      edges.map((edge) => ({
        ...edge,
        selectable: true,
        focusable: true,
        interactionWidth: 40,
        style: {
          ...(edge.style ?? {}),
          stroke: edge.id === selectedEdgeId ? "#f59e0b" : "#22d3ee",
          strokeWidth: edge.id === selectedEdgeId ? 4 : 2,
        },
      })),
    [edges, selectedEdgeId]
  );

  const selectedOperation = getPreprocessingOperation(selectedNode);
  const isPreprocessingNode = Boolean(selectedOperation);

  const categories = useMemo(
    () => [...new Set(nodeTemplates.map((item) => item.category))],
    []
  );

  const filteredTemplates = useMemo(
    () =>
      nodeTemplates.filter((item) =>
        `${item.label} ${item.category} ${item.description}`
          .toLowerCase()
          .includes(search.toLowerCase())
      ),
    [search]
  );

  useEffect(() => {
    try {
      const saved = localStorage.getItem(STORAGE_KEY);

      if (saved) {
        const parsed = JSON.parse(saved) as {
          nodes?: MLNode[];
          edges?: Edge[];
          attachedDataset?: Dataset | null;
        };

        if (Array.isArray(parsed.nodes) && Array.isArray(parsed.edges)) {
          setNodes(parsed.nodes);
          setEdges(parsed.edges);
          setAttachedDataset(parsed.attachedDataset || null);
        }
      }
    } catch {
      console.warn("Could not restore the saved Model Studio pipeline.");
    }
  }, [setNodes, setEdges]);

  const onConnect = useCallback(
    (connection: Connection) => {
      setEdges((currentEdges) =>
        addEdge(
          {
            ...connection,
            animated: true,
            selectable: true,
            focusable: true,
            interactionWidth: 40,
            style: { stroke: "#22d3ee", strokeWidth: 2 },
          },
          currentEdges
        )
      );
    },
    [setEdges]
  );

  const deleteSelectedEdge = () => {
    if (!selectedEdgeId) return;

    setEdges((currentEdges) =>
      currentEdges.filter((edge) => edge.id !== selectedEdgeId)
    );

    setSelectedEdgeId(null);
    setSaveMessage("Connection deleted");
    window.setTimeout(() => setSaveMessage(""), 2500);
  };

  const onDragStart = (
    event: DragEvent<HTMLDivElement>,
    nodeType: string
  ) => {
    event.dataTransfer.setData("application/devforge-ml-node", nodeType);
    event.dataTransfer.effectAllowed = "move";
  };

  const onDragOver = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.dataTransfer.dropEffect = "move";
  };

  const onDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();

    const nodeType = event.dataTransfer.getData(
      "application/devforge-ml-node"
    );
    const template = nodeTemplates.find((item) => item.type === nodeType);

    if (!template) return;

    const position = screenToFlowPosition({
      x: event.clientX,
      y: event.clientY,
    });

    const newNode: MLNode = {
      id: `${template.type}-${Date.now()}`,
      type: "mlNode",
      position,
      data: {
        ...template,
        config: { ...template.config },
      },
    };

    setNodes((currentNodes) => [...currentNodes, newNode]);
    setSelectedNodeId(newNode.id);
    setExecutionResult(null);
    setExecutionError("");
  };

  const updateSelectedNode = (
    field: "label" | "description",
    value: string
  ) => {
    if (!selectedNodeId) return;

    setNodes((currentNodes) =>
      currentNodes.map((node) =>
        node.id === selectedNodeId
          ? { ...node, data: { ...node.data, [field]: value } }
          : node
      )
    );
  };

  const updateNodeConfig = (key: string, value: string) => {
    if (!selectedNodeId) return;

    setNodes((currentNodes) =>
      currentNodes.map((node) =>
        node.id === selectedNodeId
          ? {
              ...node,
              data: {
                ...node.data,
                config: { ...node.data.config, [key]: value },
              },
            }
          : node
      )
    );
  };

  const deleteSelectedNode = () => {
    if (!selectedNodeId) return;

    setNodes((currentNodes) =>
      currentNodes.filter((node) => node.id !== selectedNodeId)
    );

    setEdges((currentEdges) =>
      currentEdges.filter(
        (edge) =>
          edge.source !== selectedNodeId &&
          edge.target !== selectedNodeId
      )
    );

    setSelectedNodeId(null);
    setSelectedEdgeId(null);
    setExecutionResult(null);
    setExecutionError("");
  };

  const useDataset = (dataset: Dataset) => {
    setAttachedDataset(dataset);

    setNodes((currentNodes) => {
      let foundDatasetNode = false;

      const updatedNodes = currentNodes.map((node) => {
        if (
          node.data.category !== "Data" ||
          node.data.label !== "CSV Dataset"
        ) {
          return node;
        }

        foundDatasetNode = true;

        return {
          ...node,
          data: {
            ...node.data,
            description: `Connected: ${dataset.filename}`,
            config: {
              ...node.data.config,
              filename: dataset.filename,
              dataset_id: dataset.dataset_id,
            },
          },
        };
      });

      if (foundDatasetNode) return updatedNodes;

      const template = nodeTemplates[0];

      const newNode: MLNode = {
        id: `dataset-${Date.now()}`,
        type: "mlNode",
        position: { x: 80, y: 350 },
        data: {
          ...template,
          description: `Connected: ${dataset.filename}`,
          config: {
            ...template.config,
            filename: dataset.filename,
            dataset_id: dataset.dataset_id,
          },
        },
      };

      return [...updatedNodes, newNode];
    });

    setShowDatasets(false);
    setSaveMessage(`Connected ${dataset.filename}`);
    setExecutionResult(null);
    setExecutionError("");

    window.setTimeout(() => setSaveMessage(""), 3000);
  };

  const savePipeline = () => {
    try {
      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({ nodes, edges, attachedDataset })
      );

      setSaveMessage("Pipeline saved locally");
    } catch {
      setSaveMessage("Could not save pipeline");
    }

    window.setTimeout(() => setSaveMessage(""), 2500);
  };

  const resetPipeline = () => {
    if (
      !window.confirm(
        "Reset the canvas to the default example pipeline?"
      )
    ) {
      return;
    }

    setNodes(initialNodes);
    setEdges(initialEdges);
    setSelectedNodeId(null);
    setAttachedDataset(null);
    setExecutionResult(null);
    setExecutionError("");
    setPipelineExecution(null);
    setPipelineExecutionError("");
  };

  const clearPipeline = () => {
    if (
      !window.confirm(
        "Remove all nodes and connections from the canvas?"
      )
    ) {
      return;
    }

    setNodes([]);
    setEdges([]);
    setSelectedNodeId(null);
    setAttachedDataset(null);
    setExecutionResult(null);
    setExecutionError("");
    setPipelineExecution(null);
    setPipelineExecutionError("");
  };

  /* ------------------------------------------------------------------------ */
  /* Preprocessing execution                                                  */
  /* ------------------------------------------------------------------------ */

  const executePreprocessing = async () => {
    if (!selectedNode) return;

    if (!attachedDataset) {
      setExecutionError(
        "Connect a dataset using Dataset Manager before executing this node."
      );
      setExecutionResult(null);
      return;
    }

    /*
     * Resolve the operation from the config or, for older saved
     * nodes, from the React Flow node ID.
     */
    const operation = getPreprocessingOperation(selectedNode);

    if (!operation) {
      setExecutionError(
        "Could not determine the preprocessing operation for this node."
      );
      setExecutionResult(null);
      return;
    }

    const config = selectedNode.data.config;

    const columns = (config.columns || "")
      .split(",")
      .map((column) => column.trim())
      .filter(Boolean);

    if (operation === "encode_features" && columns.length === 0) {
      setExecutionError(
        "Enter at least one column to encode. Separate multiple columns with commas."
      );
      setExecutionResult(null);
      return;
    }

    const requestBody: Record<string, unknown> = {
      dataset_id: attachedDataset.dataset_id,
      operation,
      columns,
    };

    if (operation === "handle_missing") {
      requestBody.strategy = config.strategy || "mean";
    }

    if (operation === "encode_features") {
      requestBody.strategy = config.strategy || "one_hot";
    }

    if (operation === "scale_features") {
      requestBody.strategy = config.strategy || "standard";
    }

    if (operation === "train_test_split") {
      const testSize = Number(config.test_size ?? "0.2");
      const randomState = Number(config.random_state ?? "42");

      if (
        !Number.isFinite(testSize) ||
        testSize <= 0 ||
        testSize >= 1
      ) {
        setExecutionError(
          "Test size must be a number greater than 0 and less than 1."
        );
        setExecutionResult(null);
        return;
      }

      if (
        !Number.isInteger(randomState) ||
        randomState < 0 ||
        randomState > 2147483647
      ) {
        setExecutionError(
          "Random state must be a non-negative whole number."
        );
        setExecutionResult(null);
        return;
      }

      requestBody.test_size = testSize;
      requestBody.random_state = randomState;
    }

    setIsExecuting(true);
    setExecutionError("");
    setExecutionResult(null);

    try {
      const response = await fetch(
        `${API_URL}/api/ai/model-studio/preprocessing/execute`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify(requestBody),
        }
      );

      const body = await response.json();

      if (!response.ok) {
        throw new Error(
          body.detail || "Preprocessing execution failed."
        );
      }

      if (operation === "train_test_split") {
        const splitResult = body as DatasetSplitResult;

        setExecutionResult({
          kind: "split",
          data: splitResult,
        });

        setNodes((currentNodes) =>
          currentNodes.map((node) =>
            node.id === selectedNode.id
              ? {
                  ...node,
                  data: {
                    ...node.data,
                    config: {
                      ...node.data.config,
                      train_dataset_id: splitResult.train_dataset_id,
                      test_dataset_id: splitResult.test_dataset_id,
                    },
                  },
                }
              : node
          )
        );

        setSaveMessage("Train/test split completed");
      } else {
        const result = body as PreprocessingResult;

        const processedDataset: Dataset = {
          dataset_id: result.dataset_id,
          filename: result.filename,
          created_at: result.created_at,
          file_size_bytes: 0,
          profile: result.profile,
        };

        setAttachedDataset(processedDataset);

        setNodes((currentNodes) =>
          currentNodes.map((node) => {
            if (node.id === selectedNode.id) {
              return {
                ...node,
                data: {
                  ...node.data,
                  description: `Completed: ${result.filename}`,
                },
              };
            }

            if (
              node.data.category === "Data" &&
              node.data.label === "CSV Dataset"
            ) {
              return {
                ...node,
                data: {
                  ...node.data,
                  description: `Connected: ${result.filename}`,
                  config: {
                    ...node.data.config,
                    filename: result.filename,
                    dataset_id: result.dataset_id,
                  },
                },
              };
            }

            return node;
          })
        );

        setExecutionResult({
          kind: "preprocessing",
          data: result,
        });

        setSaveMessage("Preprocessing completed");
      }

      window.setTimeout(() => setSaveMessage(""), 3000);
    } catch (err) {
      setExecutionError(
        err instanceof Error
          ? err.message
          : "Preprocessing execution failed."
      );
    } finally {
      setIsExecuting(false);
    }
  };

  /* ------------------------------------------------------------------------ */
  /* Full pipeline execution                                                  */
  /* ------------------------------------------------------------------------ */

  const executePipeline = async () => {
    if (isPipelineExecuting) return;

    if (!attachedDataset) {
      setPipelineExecutionError(
        "Connect a dataset using Dataset Manager before executing the pipeline."
      );
      setPipelineExecution(null);
      return;
    }

    if (nodes.length === 0) {
      setPipelineExecutionError("Add pipeline nodes before execution.");
      setPipelineExecution(null);
      return;
    }

    const requestBody = {
      dataset_id: attachedDataset.dataset_id,
      nodes: nodes.map((node) => ({
        id: node.id,
        type: node.type || "mlNode",
        data: {
          type: node.id.split("-")[0],
          label: node.data.label,
          description: node.data.description,
          category: node.data.category,
          config: node.data.config,
        },
      })),
      edges: edges.map((edge) => ({
        id: edge.id,
        source: edge.source,
        target: edge.target,
      })),
    };

    setIsPipelineExecuting(true);
    setPipelineExecutionError("");
    setPipelineExecution(null);

    setNodes((currentNodes) =>
      currentNodes.map((node) => ({
        ...node,
        data: { ...node.data, executionStatus: undefined },
      }))
    );

    try {
      const response = await fetch(
        `${API_URL}/api/ai/model-studio/pipeline/execute`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(requestBody),
        }
      );

      const body = await response.json();

      if (!response.ok) {
        const detail =
          typeof body.detail === "string"
            ? body.detail
            : "Pipeline execution request failed.";
        throw new Error(detail);
      }

      const result = body as PipelineExecutionResponse;

      setPipelineExecution(result);

      const statusByNode = new Map(
        result.node_results.map((item) => [item.node_id, item.status])
      );

      setNodes((currentNodes) =>
        currentNodes.map((node) => ({
          ...node,
          data: {
            ...node.data,
            executionStatus: statusByNode.get(node.id),
          },
        }))
      );

      setSaveMessage(
        result.status === "completed"
          ? "Pipeline execution completed"
          : "Pipeline execution failed"
      );

      window.setTimeout(() => setSaveMessage(""), 4000);
    } catch (error) {
      setPipelineExecutionError(
        error instanceof Error
          ? error.message
          : "An unexpected pipeline execution error occurred."
      );
    } finally {
      setIsPipelineExecuting(false);
    }
  };

  return (
    <div
      style={{
        height: "100vh",
        minHeight: 650,
        display: "flex",
        flexDirection: "column",
        background: "#080b12",
        color: "#e2e8f0",
        overflow: "hidden",
        fontFamily: "Arial, Helvetica, sans-serif",
      }}
    >
      <header
        style={{
          minHeight: 66,
          flexShrink: 0,
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          padding: "10px 22px",
          borderBottom: "1px solid #1e293b",
          background: "#0b111b",
          gap: 15,
          flexWrap: "wrap",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 13 }}>
          <div
            style={{
              width: 36,
              height: 36,
              display: "grid",
              placeItems: "center",
              borderRadius: 9,
              background: "linear-gradient(135deg, #0891b2, #2563eb)",
              color: "white",
              fontWeight: 800,
              fontSize: 17,
            }}
          >
            D
          </div>

          <div>
            <div style={{ fontWeight: 800, fontSize: 14 }}>
              DevForge <span style={{ color: "#22d3ee" }}>Model Studio</span>
            </div>
            <div style={{ color: "#64748b", fontSize: 10, marginTop: 3 }}>
              Visual machine learning pipeline designer
            </div>
          </div>
        </div>

        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: 8,
            flexWrap: "wrap",
          }}
        >
          <a href="/" style={{
              display: "inline-flex",
              alignItems: "center",
              padding: "7px 11px",
              border: "1px solid #155e75",
              borderRadius: 7,
              background: "rgba(8, 145, 178, 0.10)",
              color: "#67e8f9",
              fontSize: 11,
              fontWeight: 700,
              textDecoration: "none",
              whiteSpace: "nowrap",
            }}
          >
            &larr; Back to Home
          </a>


          <a
            href="/model-studio/monitoring"
            style={{
              display: "inline-flex",
              alignItems: "center",
              padding: "7px 11px",
              border: "1px solid #155e75",
              borderRadius: 7,
              background: "rgba(8, 145, 178, 0.10)",
              color: "#67e8f9",
              fontSize: 11,
              fontWeight: 700,
              textDecoration: "none",
              whiteSpace: "nowrap",
            }}
          >
            Model Monitoring
          </a>

          {saveMessage && (
            <span style={{ color: "#34d399", fontSize: 10 }}>
              {saveMessage}
            </span>
          )}

          <button
            onClick={() => setShowDatasets(true)}
            style={{
              ...secondaryButton,
              color: "#67e8f9",
              borderColor: "#155e75",
            }}
          >
            {String.fromCodePoint(0x1F4C1)} Datasets
          </button>

          <button onClick={resetPipeline} style={secondaryButton}>
            Reset example
          </button>

          <button onClick={clearPipeline} style={secondaryButton}>
            Clear
          </button>

          <button
            onClick={() => void executePipeline()}
            disabled={!attachedDataset || isPipelineExecuting || nodes.length === 0}
            style={{
              ...primaryButton,
              background: "#0e7490",
              opacity:
                !attachedDataset || isPipelineExecuting || nodes.length === 0
                  ? 0.5
                  : 1,
              cursor:
                !attachedDataset || isPipelineExecuting || nodes.length === 0
                  ? "not-allowed"
                  : "pointer",
            }}
            title={
              attachedDataset
                ? "Execute the complete connected machine learning pipeline"
                : "Connect a dataset first"
            }
          >
            {isPipelineExecuting ? "Executing pipeline..." : "Run full pipeline"}
          </button>

          <button onClick={savePipeline} style={primaryButton}>
            Save pipeline
          </button>
        </div>
      </header>

      <div
        style={{
          flex: 1,
          minHeight: 0,
          display: "grid",
          gridTemplateColumns: "245px minmax(0, 1fr) 290px",
        }}
      >
        {/* Node library */}
        <aside
          style={{
            minHeight: 0,
            overflowY: "auto",
            borderRight: "1px solid #1e293b",
            background: "#0b111b",
          }}
        >
          <div style={{ padding: 15 }}>
            <div style={{ marginBottom: 14 }}>
              <div style={{ color: "#f1f5f9", fontSize: 13, fontWeight: 700 }}>
                Node Library
              </div>
              <div style={{ color: "#64748b", fontSize: 11, marginTop: 5 }}>
                Drag components onto the canvas
              </div>
            </div>

            <input
              value={search}
              onChange={(event) => setSearch(event.target.value)}
              placeholder="Search components..."
              style={{ ...propertyInput, marginBottom: 17 }}
            />

            {categories.map((category) => {
              const items = filteredTemplates.filter(
                (item) => item.category === category
              );

              if (!items.length) return null;

              return (
                <div key={category} style={{ marginBottom: 19 }}>
                  <div
                    style={{
                      color: "#64748b",
                      fontSize: 10,
                      fontWeight: 700,
                      textTransform: "uppercase",
                      letterSpacing: 1,
                      marginBottom: 8,
                    }}
                  >
                    {category}
                  </div>

                  <div style={{ display: "grid", gap: 6 }}>
                    {items.map((item) => (
                      <div
                        key={item.type}
                        draggable
                        onDragStart={(event) =>
                          onDragStart(event, item.type)
                        }
                        style={{
                          display: "flex",
                          alignItems: "center",
                          gap: 9,
                          padding: "9px 10px",
                          border: "1px solid #1e293b",
                          borderRadius: 7,
                          background: "#101925",
                          cursor: "grab",
                        }}
                        onMouseEnter={(event) => {
                          event.currentTarget.style.borderColor = item.color;
                        }}
                        onMouseLeave={(event) => {
                          event.currentTarget.style.borderColor = "#1e293b";
                        }}
                      >
                        <span style={{ fontSize: 16 }}>{item.icon}</span>
                        <div style={{ minWidth: 0 }}>
                          <div
                            style={{
                              fontSize: 11,
                              fontWeight: 600,
                              color: "#cbd5e1",
                            }}
                          >
                            {item.label}
                          </div>
                          <div
                            style={{
                              fontSize: 9,
                              color: "#64748b",
                              marginTop: 3,
                            }}
                          >
                            {item.description}
                          </div>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              );
            })}
          </div>
        </aside>

        {/* Pipeline canvas */}
        <main
          onDrop={onDrop}
          onDragOver={onDragOver}
          style={{
            minWidth: 0,
            minHeight: 0,
            display: "flex",
            flexDirection: "column",
            background: "#080d15",
          }}
        >
          <div
            style={{
              height: 43,
              flexShrink: 0,
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              padding: "0 15px",
              borderBottom: "1px solid #1e293b",
              background: "#0b111b",
            }}
          >
            <div style={{ fontSize: 11, color: "#94a3b8" }}>
              Pipeline canvas
              <span style={{ color: "#475569", marginLeft: 10 }}>
                {nodes.length} nodes {"\u00b7"} {edges.length} connections
              </span>
            </div>

            <button
              onClick={() => fitView({ padding: 0.2, duration: 300 })}
              style={secondaryButton}
            >
              Fit canvas
            </button>
          </div>

          <div style={{ flex: 1, minHeight: 0 }}>
            <ReactFlow
              nodes={nodes}
              edges={visibleEdges}
              nodeTypes={nodeTypes}
              onNodesChange={onNodesChange}
              onEdgesChange={onEdgesChange}
              onConnect={onConnect}
              onNodeClick={(_, node) => {
                setSelectedNodeId(node.id);
                setSelectedEdgeId(null);
                setExecutionResult(null);
                setExecutionError("");
              }}
              onEdgeClick={(_, edge) => {
                setSelectedEdgeId(edge.id);
                setSelectedNodeId(null);
                setExecutionResult(null);
                setExecutionError("");
              }}
              onPaneClick={() => {
                setSelectedNodeId(null);
                setSelectedEdgeId(null);
              }}
              fitView
              fitViewOptions={{ padding: 0.2 }}
              deleteKeyCode="Delete"
              minZoom={0.15}
              maxZoom={2}
              defaultEdgeOptions={{
                animated: true,
                selectable: true,
                focusable: true,
                interactionWidth: 40,
                style: { stroke: "#22d3ee", strokeWidth: 2 },
              }}
              proOptions={{ hideAttribution: true }}
            >
              <Background color="#263344" gap={22} size={1} />
              <Controls
                style={{
                  background: "#111a27",
                  border: "1px solid #263344",
                  borderRadius: 8,
                }}
              />
              <MiniMap
                nodeColor={(node) =>
                  (node.data as MLNodeData).color || "#334155"
                }
                maskColor="rgba(8, 11, 18, 0.75)"
                style={{
                  background: "#0b111b",
                  border: "1px solid #263344",
                  borderRadius: 8,
                }}
              />
            </ReactFlow>
          </div>
        </main>

        {/* Properties panel */}
        <aside
          style={{
            minHeight: 0,
            overflowY: "auto",
            borderLeft: "1px solid #1e293b",
            background: "#0b111b",
            padding: 16,
          }}
        >
          <div
            style={{
              color: "#f1f5f9",
              fontWeight: 700,
              fontSize: 13,
              marginBottom: 5,
            }}
          >
            Properties
          </div>

          <div style={{ color: "#64748b", fontSize: 11, marginBottom: 19 }}>
            Configure the selected component
          </div>

          <div style={{ marginBottom: 18 }}>
            <div style={{
              color: "#94a3b8",
              fontSize: 10,
              fontWeight: 700,
              textTransform: "uppercase",
              letterSpacing: 1,
              marginBottom: 9,
            }}>
              Connections ({edges.length})
            </div>

            {edges.length === 0 ? (
              <div style={{ color: "#64748b", fontSize: 10 }}>
                No connections yet.
              </div>
            ) : (
              <div style={{ display: "grid", gap: 6 }}>
                {edges.map((edge) => {
                  const sourceName =
                    nodes.find((node) => node.id === edge.source)?.data.label ??
                    edge.source;
                  const targetName =
                    nodes.find((node) => node.id === edge.target)?.data.label ??
                    edge.target;
                  const isSelected = edge.id === selectedEdgeId;

                  return (
                    <button
                      key={edge.id}
                      type="button"
                      onClick={() => {
                        setSelectedEdgeId(edge.id);
                        setSelectedNodeId(null);
                      }}
                      style={{
                        width: "100%",
                        textAlign: "left",
                        padding: 9,
                        borderRadius: 7,
                        border: isSelected
                          ? "1px solid #f59e0b"
                          : "1px solid #263344",
                        background: isSelected
                          ? "rgba(245,158,11,0.08)"
                          : "#101925",
                        color: isSelected ? "#fbbf24" : "#cbd5e1",
                        cursor: "pointer",
                        fontSize: 10,
                      }}
                    >
                      <div>{sourceName}</div>
                      <div style={{ color: "#64748b", margin: "4px 0" }}>
                        {"\u2193"}
                      </div>
                      <div>{targetName}</div>
                    </button>
                  );
                })}
              </div>
            )}
          </div>

          {selectedEdge ? (
            <div style={{
              padding: 12,
              border: "1px solid #f59e0b",
              borderRadius: 9,
              background: "rgba(245,158,11,0.05)",
            }}>
              <div style={{
                color: "#fbbf24",
                fontSize: 12,
                fontWeight: 700,
                marginBottom: 12,
              }}>
                Connection selected
              </div>

              <div style={{ color: "#94a3b8", fontSize: 10, marginBottom: 5 }}>
                From
              </div>
              <div style={{ color: "#e2e8f0", fontSize: 11, marginBottom: 12 }}>
                {nodes.find((node) => node.id === selectedEdge.source)?.data.label ?? selectedEdge.source}
              </div>

              <div style={{ color: "#94a3b8", fontSize: 10, marginBottom: 5 }}>
                To
              </div>
              <div style={{ color: "#e2e8f0", fontSize: 11, marginBottom: 16 }}>
                {nodes.find((node) => node.id === selectedEdge.target)?.data.label ?? selectedEdge.target}
              </div>

              <button
                type="button"
                onClick={deleteSelectedEdge}
                style={{
                  width: "100%",
                  padding: "10px 12px",
                  borderRadius: 7,
                  border: "1px solid rgba(248,113,113,0.35)",
                  background: "rgba(248,113,113,0.08)",
                  color: "#fca5a5",
                  fontSize: 11,
                  fontWeight: 600,
                  cursor: "pointer",
                }}
              >
                Delete connection
              </button>
            </div>
          ) : selectedNode ? (
            <div>
              <div
                style={{
                  padding: 12,
                  background: "#111a27",
                  border: "1px solid #263344",
                  borderRadius: 9,
                  marginBottom: 18,
                }}
              >
                <div
                  style={{ display: "flex", alignItems: "center", gap: 9 }}
                >
                  <span style={{ fontSize: 22 }}>
                    {selectedNode.data.icon}
                  </span>
                  <div>
                    <div
                      style={{
                        color: "#e2e8f0",
                        fontWeight: 700,
                        fontSize: 12,
                      }}
                    >
                      {selectedNode.data.label}
                    </div>
                    <div
                      style={{
                        color: selectedNode.data.color,
                        fontSize: 9,
                        textTransform: "uppercase",
                        marginTop: 4,
                      }}
                    >
                      {selectedNode.data.category}
                    </div>
                  </div>
                </div>
              </div>

              <PropertyLabel>Component name</PropertyLabel>
              <input
                value={selectedNode.data.label}
                onChange={(event) =>
                  updateSelectedNode("label", event.target.value)
                }
                style={propertyInput}
              />

              <div style={{ marginTop: 13 }}>
                <PropertyLabel>Description</PropertyLabel>
                <textarea
                  value={selectedNode.data.description}
                  onChange={(event) =>
                    updateSelectedNode("description", event.target.value)
                  }
                  rows={3}
                  style={{
                    ...propertyInput,
                    resize: "vertical",
                    fontFamily: "inherit",
                  }}
                />
              </div>

              <div
                style={{
                  fontSize: 11,
                  fontWeight: 700,
                  color: "#cbd5e1",
                  margin: "21px 0 12px",
                }}
              >
                Configuration
              </div>

              {Object.entries(selectedNode.data.config)
                .filter(
                  ([key]) =>
                    key !== "operation" &&
                    key !== "train_dataset_id" &&
                    key !== "test_dataset_id" &&
                    key !== "dataset_id" &&
                    key !== "target_column"
                )
                .map(([key, value]) => {
                  /*
                   * Use the resolved operation, not only config.operation.
                   * This is important for older saved nodes.
                   */
                  const isStrategy =
                    key === "strategy" &&
                    selectedOperation !== undefined;

                  const strategyOptions =
                    selectedOperation === "handle_missing"
                      ? ["mean", "median", "mode", "drop_rows"]
                      : selectedOperation === "encode_features"
                        ? ["one_hot", "label"]
                        : selectedOperation === "scale_features"
                          ? ["standard", "minmax"]
                          : [];

                  return (
                    <div key={key} style={{ marginBottom: 13 }}>
                      <PropertyLabel>
                        {key === "columns"
                          ? "Columns (comma-separated)"
                          : key.replaceAll("_", " ")}
                      </PropertyLabel>

                      {isStrategy ? (
                        <select
                          value={value}
                          onChange={(event) =>
                            updateNodeConfig(key, event.target.value)
                          }
                          style={propertyInput}
                        >
                          {strategyOptions.map((option) => (
                            <option key={option} value={option}>
                              {option.replaceAll("_", " ")}
                            </option>
                          ))}
                        </select>
                      ) : (
                        <input
                          value={value}
                          onChange={(event) =>
                            updateNodeConfig(key, event.target.value)
                          }
                          placeholder={
                            key === "columns"
                              ? "e.g. age, income"
                              : undefined
                          }
                          style={propertyInput}
                        />
                      )}

                      {key === "columns" && (
                        <div
                          style={{
                            color: "#64748b",
                            fontSize: 9,
                            marginTop: 5,
                            lineHeight: 1.5,
                          }}
                        >
                          Leave empty to use all applicable columns, except
                          feature encoding which requires explicit columns.
                        </div>
                      )}
                    </div>
                  );
                })}

              {(selectedNode.id.startsWith("classification-") ||
                selectedNode.id.startsWith("regression-") || selectedNode.id.startsWith("trainer-")) && (
                <div style={{ marginBottom: 15 }}>
                  <PropertyLabel>Target Column</PropertyLabel>
                  <select
                    value={
                      attachedDataset?.profile.columns.some(
                        (column) =>
                          column.name === selectedNode.data.config.target_column
                      )
                        ? selectedNode.data.config.target_column
                        : ""
                    }
                    onChange={(event) =>
                      updateNodeConfig("target_column", event.target.value)
                    }
                    style={propertyInput}
                  >
                    <option value="" disabled>
                      Select a target column
                    </option>
                    {(attachedDataset?.profile.columns || []).map((column) => (
                      <option key={column.name} value={column.name}>
                        {column.name} ({column.data_type})
                      </option>
                    ))}
                  </select>
                  <div
                    style={{
                      color: "#64748b",
                      fontSize: 9,
                      marginTop: 5,
                      lineHeight: 1.5,
                    }}
                  >
                    Select the dataset column the model should predict.
                    {!attachedDataset &&
                      " Attach a dataset to see available columns."}
                  </div>
                </div>
              )}

              {selectedNode.data.config.train_dataset_id && (
                <div
                  style={{
                    padding: 10,
                    marginBottom: 10,
                    border: "1px solid #164e63",
                    borderRadius: 7,
                    background: "rgba(8,145,178,0.08)",
                    fontSize: 9,
                    overflowWrap: "anywhere",
                  }}
                >
                  <div style={{ color: "#67e8f9", fontWeight: 700 }}>
                    TRAIN DATASET ID
                  </div>
                  <div style={{ color: "#cbd5e1", marginTop: 5 }}>
                    {selectedNode.data.config.train_dataset_id}
                  </div>
                  <div
                    style={{
                      color: "#67e8f9",
                      fontWeight: 700,
                      marginTop: 10,
                    }}
                  >
                    TEST DATASET ID
                  </div>
                  <div style={{ color: "#cbd5e1", marginTop: 5 }}>
                    {selectedNode.data.config.test_dataset_id}
                  </div>
                </div>
              )}

              {isPreprocessingNode && (
                <div
                  style={{
                    marginTop: 18,
                    padding: 12,
                    border: "1px solid #164e63",
                    background: "rgba(8,145,178,0.08)",
                    borderRadius: 8,
                  }}
                >
                  <div
                    style={{
                      color: "#67e8f9",
                      fontSize: 10,
                      fontWeight: 700,
                      marginBottom: 7,
                    }}
                  >
                    BACKEND EXECUTION
                  </div>

                  <div
                    style={{
                      color: "#94a3b8",
                      fontSize: 10,
                      lineHeight: 1.6,
                      marginBottom: 11,
                    }}
                  >
                    Execute this preprocessing operation against the currently
                    connected dataset.
                  </div>

                  <button
                    onClick={() => void executePreprocessing()}
                    disabled={isExecuting}
                    style={{
                      ...primaryButton,
                      width: "100%",
                      opacity: isExecuting ? 0.6 : 1,
                      cursor: isExecuting ? "wait" : "pointer",
                    }}
                  >
                    {isExecuting ? "Executing..." : "\u25b6 Execute node"}
                  </button>

                  {executionError && (
                    <div
                      style={{
                        marginTop: 11,
                        padding: 9,
                        borderRadius: 6,
                        border: "1px solid #7f1d1d",
                        background: "rgba(127,29,29,0.16)",
                        color: "#fca5a5",
                        fontSize: 10,
                        lineHeight: 1.5,
                        overflowWrap: "anywhere",
                      }}
                    >
                      {executionError}
                    </div>
                  )}

                  {executionResult?.kind === "preprocessing" && (
                    <div
                      style={{
                        marginTop: 11,
                        padding: 10,
                        borderRadius: 6,
                        border: "1px solid #14532d",
                        background: "rgba(20,83,45,0.14)",
                      }}
                    >
                      <div
                        style={{
                          color: "#86efac",
                          fontWeight: 700,
                          fontSize: 10,
                        }}
                      >
                        {"\u2713"} Operation completed
                      </div>

                      <div
                        style={{
                          color: "#cbd5e1",
                          fontSize: 10,
                          marginTop: 7,
                          lineHeight: 1.6,
                        }}
                      >
                        {executionResult.data.message}
                      </div>

                      <div
                        style={{
                          color: "#94a3b8",
                          fontSize: 9,
                          marginTop: 8,
                          lineHeight: 1.7,
                        }}
                      >
                        Rows: {executionResult.data.profile.row_count}
                        <br />
                        Columns: {executionResult.data.profile.column_count}
                        <br />
                        Dataset ID:
                        <br />
                        <span style={{ overflowWrap: "anywhere" }}>
                          {executionResult.data.dataset_id}
                        </span>
                      </div>

                      <div
                        style={{
                          color: "#67e8f9",
                          fontSize: 9,
                          marginTop: 8,
                        }}
                      >
                        Connected dataset updated to the processed output.
                      </div>
                    </div>
                  )}

                  {executionResult?.kind === "split" && (
                    <div
                      style={{
                        marginTop: 11,
                        padding: 10,
                        borderRadius: 6,
                        border: "1px solid #14532d",
                        background: "rgba(20,83,45,0.14)",
                      }}
                    >
                      <div
                        style={{
                          color: "#86efac",
                          fontWeight: 700,
                          fontSize: 10,
                        }}
                      >
                        {"\u2713"} Split completed
                      </div>

                      <div
                        style={{
                          color: "#cbd5e1",
                          fontSize: 10,
                          marginTop: 7,
                        }}
                      >
                        {executionResult.data.message}
                      </div>

                      <div
                        style={{
                          color: "#94a3b8",
                          fontSize: 10,
                          marginTop: 8,
                          lineHeight: 1.8,
                        }}
                      >
                        Training rows: {executionResult.data.train_rows}
                        <br />
                        Testing rows: {executionResult.data.test_rows}
                      </div>

                      <div
                        style={{
                          color: "#67e8f9",
                          fontSize: 9,
                          marginTop: 8,
                        }}
                      >
                        Both dataset IDs have been saved in this node's
                        configuration.
                      </div>
                    </div>
                  )}
                </div>
              )}

              <button
                onClick={deleteSelectedNode}
                style={{
                  ...secondaryButton,
                  width: "100%",
                  marginTop: 15,
                  color: "#f87171",
                  borderColor: "#7f1d1d",
                }}
              >
                Delete component
              </button>
            </div>
          ) : (
            <div
              style={{
                padding: 18,
                textAlign: "center",
                border: "1px dashed #334155",
                borderRadius: 9,
                marginTop: 12,
              }}
            >
              <div style={{ fontSize: 25, marginBottom: 10 }}>{String.fromCodePoint(0x2699, 0xFE0F)}</div>
              <div
                style={{
                  color: "#cbd5e1",
                  fontSize: 12,
                  fontWeight: 600,
                  marginBottom: 6,
                }}
              >
                No component selected
              </div>
              <div
                style={{
                  color: "#64748b",
                  fontSize: 10,
                  lineHeight: 1.6,
                }}
              >
                Select a component on the canvas to view and edit its
                properties.
              </div>
            </div>
          )}

          {/* Full pipeline execution report */}
          {(pipelineExecution || pipelineExecutionError || isPipelineExecuting) && (
            <div
              style={{
                marginTop: 18,
                padding: 12,
                border: "1px solid #164e63",
                background: "rgba(8,145,178,0.08)",
                borderRadius: 8,
              }}
            >
              <div
                style={{
                  color: "#67e8f9",
                  fontSize: 10,
                  fontWeight: 700,
                  marginBottom: 9,
                }}
              >
                FULL PIPELINE EXECUTION
              </div>

              {isPipelineExecuting && (
                <div style={{ color: "#67e8f9", fontSize: 11 }}>
                  Executing connected nodes. Please wait...
                </div>
              )}

              {pipelineExecutionError && (
                <div
                  style={{
                    padding: 9,
                    borderRadius: 6,
                    border: "1px solid #7f1d1d",
                    background: "rgba(127,29,29,0.16)",
                    color: "#fca5a5",
                    fontSize: 10,
                    lineHeight: 1.5,
                    overflowWrap: "anywhere",
                  }}
                >
                  {pipelineExecutionError}
                </div>
              )}

              {pipelineExecution && (
                <>
                  <div
                    style={{
                      color:
                        pipelineExecution.status === "completed"
                          ? "#34d399"
                          : "#f87171",
                      fontSize: 11,
                      fontWeight: 700,
                      marginBottom: 7,
                    }}
                  >
                    {pipelineExecution.status.toUpperCase()}
                  </div>

                  <div
                    style={{
                      color: "#cbd5e1",
                      fontSize: 10,
                      lineHeight: 1.6,
                    }}
                  >
                    {pipelineExecution.message}
                  </div>

                  <div
                    style={{
                      color: "#94a3b8",
                      fontSize: 9,
                      marginTop: 8,
                      overflowWrap: "anywhere",
                    }}
                  >
                    Execution ID: {pipelineExecution.execution_id}
                  </div>

                  {pipelineExecution.model && (
                    <div
                      style={{
                        marginTop: 12,
                        padding: 9,
                        border: "1px solid #14532d",
                        borderRadius: 6,
                        background: "rgba(20,83,45,0.14)",
                      }}
                    >
                      <div
                        style={{
                          color: "#86efac",
                          fontSize: 10,
                          fontWeight: 700,
                        }}
                      >
                        TRAINED MODEL
                      </div>
                      <div
                        style={{
                          color: "#e2e8f0",
                          fontSize: 10,
                          marginTop: 6,
                          overflowWrap: "anywhere",
                        }}
                      >
                        {String(
                          pipelineExecution.model.model_name ??
                          pipelineExecution.model.model_id ??
                          "Model artifact created"
                        )}
                      </div>
                    </div>
                  )}

                  {Object.keys(pipelineExecution.metrics).length > 0 && (
                    <div style={{ marginTop: 12 }}>
                      <div
                        style={{
                          color: "#67e8f9",
                          fontSize: 10,
                          fontWeight: 700,
                          marginBottom: 6,
                        }}
                      >
                        MODEL METRICS
                      </div>

                      {Object.entries(pipelineExecution.metrics).map(
                        ([key, value]) => (
                          <div
                            key={key}
                            style={{
                              display: "flex",
                              justifyContent: "space-between",
                              gap: 8,
                              padding: "5px 0",
                              borderBottom: "1px solid #1e293b",
                              fontSize: 9,
                            }}
                          >
                            <span style={{ color: "#94a3b8" }}>{key}</span>
                            <span
                              style={{
                                color: "#e2e8f0",
                                textAlign: "right",
                                overflowWrap: "anywhere",
                              }}
                            >
                              {typeof value === "number"
                                ? value.toFixed(4)
                                : JSON.stringify(value)}
                            </span>
                          </div>
                        )
                      )}
                    </div>
                  )}

                  <div style={{ marginTop: 12 }}>
                    <div
                      style={{
                        color: "#67e8f9",
                        fontSize: 10,
                        fontWeight: 700,
                        marginBottom: 7,
                      }}
                    >
                      NODE EXECUTION RESULTS
                    </div>

                    {pipelineExecution.node_results.map((item) => (
                      <div
                        key={item.node_id}
                        style={{
                          padding: 8,
                          marginBottom: 6,
                          borderRadius: 6,
                          background: "#0b111b",
                          border: "1px solid #263344",
                        }}
                      >
                        <div
                          style={{
                            display: "flex",
                            justifyContent: "space-between",
                            gap: 6,
                            fontSize: 9,
                            fontWeight: 700,
                          }}
                        >
                          <span style={{ color: "#e2e8f0" }}>
                            {item.label}
                          </span>
                          <span
                            style={{
                              color:
                                item.status === "completed"
                                  ? "#34d399"
                                  : item.status === "failed"
                                    ? "#f87171"
                                    : "#fbbf24",
                            }}
                          >
                            {item.status.toUpperCase()}
                          </span>
                        </div>
                        <div
                          style={{
                            color: "#94a3b8",
                            fontSize: 9,
                            lineHeight: 1.5,
                            marginTop: 5,
                          }}
                        >
                          {item.message}
                        </div>
                      </div>
                    ))}
                  </div>

                  {pipelineExecution.logs.length > 0 && (
                    <div style={{ marginTop: 12 }}>
                      <div
                        style={{
                          color: "#67e8f9",
                          fontSize: 10,
                          fontWeight: 700,
                          marginBottom: 6,
                        }}
                      >
                        EXECUTION LOGS
                      </div>
                      <div
                        style={{
                          maxHeight: 180,
                          overflowY: "auto",
                          padding: 8,
                          borderRadius: 6,
                          background: "#080b12",
                          color: "#94a3b8",
                          fontSize: 9,
                          lineHeight: 1.7,
                          overflowWrap: "anywhere",
                        }}
                      >
                        {pipelineExecution.logs.map((log, index) => (
                          <div key={`${index}-${log}`}>{log}</div>
                        ))}
                      </div>
                    </div>
                  )}
                </>
              )}
            </div>
          )}

          {/* Connected dataset */}
          <div
            style={{
              marginTop: 25,
              padding: 12,
              border: "1px solid #164e63",
              background: "rgba(8,145,178,0.08)",
              borderRadius: 8,
            }}
          >
            <div
              style={{
                color: "#67e8f9",
                fontSize: 10,
                fontWeight: 700,
                marginBottom: 6,
              }}
            >
              CONNECTED DATASET
            </div>

            {attachedDataset ? (
              <>
                <div
                  style={{
                    color: "#e2e8f0",
                    fontSize: 11,
                    fontWeight: 700,
                    overflowWrap: "anywhere",
                  }}
                >
                  {attachedDataset.filename}
                </div>
                <div
                  style={{ color: "#94a3b8", fontSize: 10, marginTop: 5 }}
                >
                  {attachedDataset.profile.row_count} rows {"\u00b7"}{" "}
                  {attachedDataset.profile.column_count} columns
                </div>
                <div
                  style={{
                    color: "#64748b",
                    fontSize: 9,
                    marginTop: 5,
                    overflowWrap: "anywhere",
                  }}
                >
                  ID: {attachedDataset.dataset_id}
                </div>
                <button
                  onClick={() => setShowDatasets(true)}
                  style={{
                    ...secondaryButton,
                    width: "100%",
                    marginTop: 10,
                  }}
                >
                  Change dataset
                </button>
              </>
            ) : (
              <div
                style={{
                  color: "#94a3b8",
                  fontSize: 10,
                  lineHeight: 1.6,
                }}
              >
                No dataset connected. Open Dataset Manager to upload or select
                a CSV file.
                <button
                  onClick={() => setShowDatasets(true)}
                  style={{
                    ...secondaryButton,
                    width: "100%",
                    marginTop: 10,
                  }}
                >
                  Open Dataset Manager
                </button>
              </div>
            )}
          </div>

          {/* Stage status */}
          <div
            style={{
              marginTop: 15,
              padding: 12,
              border: "1px solid #334155",
              background: "rgba(51,65,85,0.12)",
              borderRadius: 8,
            }}
          >
            <div
              style={{
                color: "#94a3b8",
                fontSize: 10,
                fontWeight: 700,
                marginBottom: 6,
              }}
            >
              STAGE 14.5
            </div>
            <div
              style={{
                color: "#64748b",
                fontSize: 10,
                lineHeight: 1.6,
              }}
            >
              Dataset upload, preprocessing, model training, evaluation,
full pipeline execution and MLflow experiment tracking are connected.
            </div>
          </div>
        </aside>
      </div>

      <footer
        style={{
          height: 30,
          flexShrink: 0,
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          padding: "0 15px",
          borderTop: "1px solid #1e293b",
          background: "#0b111b",
          color: "#64748b",
          fontSize: 10,
        }}
      >
        <span>
          <span style={{ color: "#34d399" }}>{String.fromCodePoint(0x25CF)}</span> Model Studio ready
        </span>
        <span>DevForge AI {"\u00b7"} Machine Learning Workspace</span>
      </footer>

      {showDatasets && (
        <DatasetManager
          onClose={() => setShowDatasets(false)}
          onUseDataset={useDataset}
        />
      )}
    </div>
  );
}

type TrackingExperiment = {
  experiment_id: string;
  name: string;
  artifact_location: string;
  lifecycle_stage: string;
};

type TrackingRun = {
  run_id: string;
  experiment_id: string;
  status: string;
  start_time: number | null;
  end_time: number | null;
  artifact_uri: string;
  params: Record<string, string>;
  metrics: Record<string, number>;
  tags: Record<string, string>;
};

type TrackingVersion = {
  name: string;
  version: string;
  run_id: string;
  status: string;
  current_stage: string;
  source: string;
  description?: string | null;
  creation_timestamp?: number;
  last_updated_timestamp?: number;
  aliases?: string[];
  tags?: Record<string, string>;
};

type TrackingModel = {
  name: string;
  description: string | null;
  latest_versions: TrackingVersion[];
};

type TrackingModelDetails = {
  name: string;
  description: string | null;
  creation_timestamp?: number;
  last_updated_timestamp?: number;
  aliases: Record<string, string>;
  tags: Record<string, string>;
  versions: TrackingVersion[];
};

async function trackingRequest<T>(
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

function formatTrackingDate(timestamp: number | null | undefined) {
  if (!timestamp) return "\u2014";

  return new Date(timestamp).toLocaleString();
}

function TrackingMetric({
  label,
  value,
}: {
  label: string;
  value: string | number;
}) {
  return (
    <div
      style={{
        padding: 14,
        border: "1px solid #1e293b",
        borderRadius: 9,
        background: "#0b111b",
        minWidth: 0,
      }}
    >
      <div
        style={{
          color: "#64748b",
          fontSize: 10,
          textTransform: "uppercase",
          letterSpacing: 0.8,
        }}
      >
        {label}
      </div>
      <div
        style={{
          color: "#e2e8f0",
          fontSize: 22,
          fontWeight: 800,
          marginTop: 7,
          overflowWrap: "anywhere",
        }}
      >
        {value}
      </div>
    </div>
  );
}

function ExperimentTrackingPanel() {
  const [experiments, setExperiments] = useState<TrackingExperiment[]>([]);
  const [runs, setRuns] = useState<TrackingRun[]>([]);
  const [models, setModels] = useState<TrackingModel[]>([]);
  const [versions, setVersions] = useState<TrackingVersion[]>([]);
  const [selectedExperiment, setSelectedExperiment] = useState("");
  const [expandedModel, setExpandedModel] = useState("");
  const [loading, setLoading] = useState(true);
  const [versionsLoading, setVersionsLoading] = useState(false);
  const [error, setError] = useState("");
  const [versionError, setVersionError] = useState("");
  const [lastUpdated, setLastUpdated] = useState("");

  // Model Registry lifecycle state
  const [modelDetails, setModelDetails] =
    useState<TrackingModelDetails | null>(null);
  const [registryBusy, setRegistryBusy] = useState("");
  const [registryMessage, setRegistryMessage] = useState("");
  const [registryError, setRegistryError] = useState("");
  const [modelDescriptionDraft, setModelDescriptionDraft] = useState("");
  const [modelTagKey, setModelTagKey] = useState("");
  const [modelTagValue, setModelTagValue] = useState("");
  const [versionDescriptionDrafts, setVersionDescriptionDrafts] =
    useState<Record<string, string>>({});
  const [versionTagDrafts, setVersionTagDrafts] = useState<
    Record<string, { key: string; value: string }>
  >({});

  const loadRuns = useCallback(async (experimentId: string) => {
    if (!experimentId) {
      setRuns([]);
      return;
    }

    const result = await trackingRequest<TrackingRun[]>(
      `/api/ai/model-studio/mlflow/experiments/${encodeURIComponent(experimentId)}/runs?max_results=100`
    );

    setRuns(result);
  }, []);

  const loadTracking = useCallback(async () => {
    setLoading(true);
    setError("");

    try {
      const [experimentData, modelData] = await Promise.all([
        trackingRequest<TrackingExperiment[]>(
          "/api/ai/model-studio/mlflow/experiments"
        ),
        trackingRequest<TrackingModel[]>(
          "/api/ai/model-studio/mlflow/models"
        ),
      ]);

      setExperiments(experimentData);
      setModels(modelData);

      const preferred =
        experimentData.find(
          (item) => item.name === "DevForge Model Studio"
        ) || experimentData[0];

      const experimentId = preferred?.experiment_id || "";
      setSelectedExperiment(experimentId);

      await loadRuns(experimentId);
      setLastUpdated(new Date().toLocaleTimeString());
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Could not load MLflow tracking data."
      );
    } finally {
      setLoading(false);
    }
  }, [loadRuns]);

  useEffect(() => {
    void loadTracking();
  }, [loadTracking]);

  const handleExperimentChange = async (experimentId: string) => {
    setSelectedExperiment(experimentId);
    setRuns([]);
    setError("");

    try {
      await loadRuns(experimentId);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Could not load experiment runs."
      );
    }
  };

  const loadModelDetails = async (modelName: string) => {
    const result = await trackingRequest<TrackingModelDetails>(
      `/api/ai/model-studio/mlflow/models/${encodeURIComponent(modelName)}/details`
    );

    setModelDetails(result);
    setVersions(result.versions || []);
    setModelDescriptionDraft(result.description || "");
    setVersionDescriptionDrafts(
      Object.fromEntries(
        (result.versions || []).map((version) => [
          version.version,
          version.description || "",
        ])
      )
    );
  };

  const handleModelClick = async (modelName: string) => {
    if (expandedModel === modelName) {
      setExpandedModel("");
      setVersions([]);
      setModelDetails(null);
      setVersionError("");
      setRegistryMessage("");
      setRegistryError("");
      return;
    }

    setExpandedModel(modelName);
    setVersions([]);
    setModelDetails(null);
    setVersionError("");
    setRegistryMessage("");
    setRegistryError("");
    setVersionsLoading(true);

    try {
      await loadModelDetails(modelName);
    } catch (err) {
      setVersionError(
        err instanceof Error ? err.message : "Could not load model details."
      );
    } finally {
      setVersionsLoading(false);
    }
  };

  const runRegistryAction = async (
    actionKey: string,
    successMessage: string,
    operation: () => Promise<unknown>
  ) => {
    if (!expandedModel) return;

    setRegistryBusy(actionKey);
    setRegistryMessage("");
    setRegistryError("");

    try {
      await operation();
      await loadModelDetails(expandedModel);

      const refreshedModels = await trackingRequest<TrackingModel[]>(
        "/api/ai/model-studio/mlflow/models"
      );
      setModels(refreshedModels);
      setRegistryMessage(successMessage);
    } catch (err) {
      setRegistryError(
        err instanceof Error ? err.message : "The registry action failed."
      );
    } finally {
      setRegistryBusy("");
    }
  };

  const assignModelAlias = (alias: "candidate" | "champion", version: string) =>
    runRegistryAction(
      `${alias}-${version}`,
      `${alias === "champion" ? "Champion" : "Candidate"} assigned to version ${version}.`,
      () =>
        trackingRequest(
          `/api/ai/model-studio/mlflow/models/${encodeURIComponent(expandedModel)}/aliases/${alias}`,
          {
            method: "PUT",
            body: JSON.stringify({ version }),
          }
        )
    );

  const removeModelAlias = (alias: "candidate" | "champion") =>
    runRegistryAction(
      `remove-${alias}`,
      `${alias === "champion" ? "Champion" : "Candidate"} alias removed.`,
      () =>
        trackingRequest(
          `/api/ai/model-studio/mlflow/models/${encodeURIComponent(expandedModel)}/aliases/${alias}`,
          { method: "DELETE" }
        )
    );

  const saveModelDescription = () =>
    runRegistryAction(
      "model-description",
      "Model description updated.",
      () =>
        trackingRequest(
          `/api/ai/model-studio/mlflow/models/${encodeURIComponent(expandedModel)}/description`,
          {
            method: "PATCH",
            body: JSON.stringify({ description: modelDescriptionDraft }),
          }
        )
    );

  const saveVersionDescription = (version: string) =>
    runRegistryAction(
      `version-description-${version}`,
      `Version ${version} description updated.`,
      () =>
        trackingRequest(
          `/api/ai/model-studio/mlflow/models/${encodeURIComponent(expandedModel)}/versions/${encodeURIComponent(version)}/description`,
          {
            method: "PATCH",
            body: JSON.stringify({
              description: versionDescriptionDrafts[version] || "",
            }),
          }
        )
    );

  const saveModelTag = () => {
    const key = modelTagKey.trim();
    if (!key) {
      setRegistryError("Enter a tag key before saving.");
      return;
    }

    void runRegistryAction(
      "model-tag",
      `Model tag '${key}' saved.`,
      () =>
        trackingRequest(
          `/api/ai/model-studio/mlflow/models/${encodeURIComponent(expandedModel)}/tags`,
          {
            method: "PUT",
            body: JSON.stringify({ key, value: modelTagValue }),
          }
        )
    ).then(() => {
      setModelTagKey("");
      setModelTagValue("");
    });
  };

  const deleteModelTag = (key: string) =>
    runRegistryAction(
      `delete-model-tag-${key}`,
      `Model tag '${key}' deleted.`,
      () =>
        trackingRequest(
          `/api/ai/model-studio/mlflow/models/${encodeURIComponent(expandedModel)}/tags/${encodeURIComponent(key)}`,
          { method: "DELETE" }
        )
    );

  const saveVersionTag = (
    version: string,
    key: string,
    value: string
  ) => {
    if (!key.trim()) {
      setRegistryError("Enter a version tag key before saving.");
      return;
    }

    void runRegistryAction(
      `version-tag-${version}`,
      `Tag saved on version ${version}.`,
      () =>
        trackingRequest(
          `/api/ai/model-studio/mlflow/models/${encodeURIComponent(expandedModel)}/versions/${encodeURIComponent(version)}/tags`,
          {
            method: "PUT",
            body: JSON.stringify({ key: key.trim(), value }),
          }
        )
    ).then(() => {
      setVersionTagDrafts((current) => ({
        ...current,
        [version]: { key: "", value: "" },
      }));
    });
  };

  const deleteVersionTag = (version: string, key: string) =>
    runRegistryAction(
      `delete-version-tag-${version}-${key}`,
      `Tag '${key}' deleted from version ${version}.`,
      () =>
        trackingRequest(
          `/api/ai/model-studio/mlflow/models/${encodeURIComponent(expandedModel)}/versions/${encodeURIComponent(version)}/tags/${encodeURIComponent(key)}`,
          { method: "DELETE" }
        )
    );

  const selectedExperimentName =
    experiments.find(
      (item) => item.experiment_id === selectedExperiment
    )?.name || "No experiment selected";

  const completedRuns = runs.filter(
    (run) => run.status === "FINISHED"
  ).length;

  const failedRuns = runs.filter(
    (run) => run.status === "FAILED"
  ).length;

  const panelCard: React.CSSProperties = {
    background: "#0b111b",
    border: "1px solid #1e293b",
    borderRadius: 10,
    padding: 16,
    minWidth: 0,
  };

  const smallLabel: React.CSSProperties = {
    color: "#64748b",
    fontSize: 10,
    textTransform: "uppercase",
    letterSpacing: 0.8,
    fontWeight: 700,
  };

  const tableCell: React.CSSProperties = {
    padding: "11px 12px",
    borderBottom: "1px solid #1e293b",
    textAlign: "left",
    verticalAlign: "top",
    fontSize: 11,
    overflowWrap: "anywhere",
  };

  return (
    <section
      style={{
        padding: "24px",
        background: "#080b12",
        color: "#e2e8f0",
        borderTop: "1px solid #1e293b",
        fontFamily: "Arial, Helvetica, sans-serif",
      }}
    >
      <div
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          flexWrap: "wrap",
          gap: 14,
          marginBottom: 20,
        }}
      >
        <div>
          <div style={{ fontSize: 18, fontWeight: 800 }}>
            Experiment Tracking
            <span style={{ color: "#22d3ee" }}> / MLflow</span>
          </div>
          <div style={{ color: "#64748b", fontSize: 11, marginTop: 5 }}>
            Training history, experiment metrics and registered model versions
          </div>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          {lastUpdated && (
            <span style={{ color: "#64748b", fontSize: 10 }}>
              Updated {lastUpdated}
            </span>
          )}
          <button
            onClick={() => void loadTracking()}
            disabled={loading}
            style={{
              background: "#164e63",
              border: "1px solid #0e7490",
              borderRadius: 7,
              padding: "9px 14px",
              color: "#cffafe",
              fontSize: 11,
              fontWeight: 700,
              cursor: loading ? "wait" : "pointer",
              opacity: loading ? 0.6 : 1,
            }}
          >
            {loading ? "Refreshing..." : "\u21bb Refresh tracking"}
          </button>
        </div>
      </div>

      {error && (
        <div
          style={{
            padding: 13,
            marginBottom: 16,
            background: "rgba(127,29,29,0.18)",
            border: "1px solid #7f1d1d",
            borderRadius: 8,
            color: "#fca5a5",
            fontSize: 11,
          }}
        >
          {error}
          <div style={{ color: "#94a3b8", marginTop: 5 }}>
            Confirm that the DevForge AI backend is running and MLflow storage
            has initialized.
          </div>
        </div>
      )}

      {loading ? (
        <div style={{ ...panelCard, color: "#94a3b8", fontSize: 12 }}>
          Loading MLflow experiments and registered models...
        </div>
      ) : (
        <>
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))",
              gap: 12,
              marginBottom: 18,
            }}
          >
            <TrackingMetric
              label="Experiments"
              value={experiments.length}
            />
            <TrackingMetric label="Training runs" value={runs.length} />
            <TrackingMetric label="Completed runs" value={completedRuns} />
            <TrackingMetric label="Failed runs" value={failedRuns} />
            <TrackingMetric label="Registered models" value={models.length} />
          </div>

          <div
            style={{
              display: "grid",
              gridTemplateColumns: "minmax(0, 1.7fr) minmax(280px, 1fr)",
              gap: 16,
              alignItems: "start",
            }}
          >
            <div style={panelCard}>
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  flexWrap: "wrap",
                  gap: 10,
                  marginBottom: 15,
                }}
              >
                <div style={{ fontSize: 13, fontWeight: 800 }}>
                  Training runs
                </div>

                <select
                  value={selectedExperiment}
                  onChange={(event) =>
                    void handleExperimentChange(event.target.value)
                  }
                  style={{
                    background: "#111827",
                    border: "1px solid #334155",
                    borderRadius: 6,
                    color: "#cbd5e1",
                    padding: "7px 9px",
                    fontSize: 11,
                    maxWidth: "100%",
                  }}
                >
                  {experiments.length === 0 && (
                    <option value="">No experiments available</option>
                  )}
                  {experiments.map((experiment) => (
                    <option
                      key={experiment.experiment_id}
                      value={experiment.experiment_id}
                    >
                      {experiment.name}
                    </option>
                  ))}
                </select>
              </div>

              <div style={{ ...smallLabel, marginBottom: 10 }}>
                {selectedExperimentName}
              </div>

              {runs.length === 0 ? (
                <div
                  style={{
                    padding: "28px 12px",
                    textAlign: "center",
                    color: "#64748b",
                    fontSize: 11,
                  }}
                >
                  No training runs recorded for this experiment yet.
                  <div style={{ marginTop: 7 }}>
                    Train a model in Model Studio to create the first run.
                  </div>
                </div>
              ) : (
                <div style={{ overflowX: "auto" }}>
                  <table
                    style={{
                      width: "100%",
                      borderCollapse: "collapse",
                      minWidth: 530,
                    }}
                  >
                    <thead>
                      <tr style={{ color: "#64748b" }}>
                        <th style={tableCell}>Run</th>
                        <th style={tableCell}>Status</th>
                        <th style={tableCell}>Started</th>
                        <th style={tableCell}>Key metrics</th>
                      </tr>
                    </thead>
                    <tbody>
                      {runs.map((run) => {
                        const metrics = Object.entries(run.metrics || {});
                        const statusColor =
                          run.status === "FINISHED"
                            ? "#34d399"
                            : run.status === "FAILED"
                              ? "#f87171"
                              : "#fbbf24";

                        return (
                          <tr key={run.run_id}>
                            <td style={tableCell}>
                              <div
                                style={{
                                  color: "#67e8f9",
                                  fontWeight: 700,
                                }}
                              >
                                {run.tags?.["mlflow.runName"] || "Training run"}
                              </div>
                              <div
                                style={{
                                  color: "#64748b",
                                  fontSize: 9,
                                  marginTop: 5,
                                  maxWidth: 160,
                                  overflowWrap: "anywhere",
                                }}
                              >
                                {run.run_id}
                              </div>
                            </td>
                            <td style={tableCell}>
                              <span
                                style={{
                                  color: statusColor,
                                  fontWeight: 700,
                                }}
                              >
                                {run.status}
                              </span>
                            </td>
                            <td style={tableCell}>
                              {formatTrackingDate(run.start_time)}
                            </td>
                            <td style={tableCell}>
                              {metrics.length ? (
                                metrics.slice(0, 3).map(([key, value]) => (
                                  <div
                                    key={key}
                                    style={{
                                      color: "#cbd5e1",
                                      marginBottom: 4,
                                    }}
                                  >
                                    <span style={{ color: "#64748b" }}>
                                      {key}:
                                    </span>{" "}
                                    {Number(value).toFixed(4)}
                                  </div>
                                ))
                              ) : (
                                <span style={{ color: "#64748b" }}>\u2014</span>
                              )}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              )}

              {runs.length > 0 && (
                <div style={{ marginTop: 14 }}>
                  <div style={smallLabel}>Run details</div>
                  {runs.slice(0, 10).map((run) => (
                    <details
                      key={`${run.run_id}-details`}
                      style={{
                        borderTop: "1px solid #1e293b",
                        padding: "10px 0",
                      }}
                    >
                      <summary
                        style={{
                          color: "#94a3b8",
                          fontSize: 10,
                          cursor: "pointer",
                        }}
                      >
                        Parameters, tags and full metrics \u2014 {run.run_id}
                      </summary>
                      <div
                        style={{
                          display: "grid",
                          gridTemplateColumns: "repeat(auto-fit, minmax(180px, 1fr))",
                          gap: 12,
                          marginTop: 10,
                        }}
                      >
                        {[
                          ["Parameters", run.params],
                          ["Metrics", run.metrics],
                          ["Tags", run.tags],
                        ].map(([heading, values]) => (
                          <div
                            key={heading as string}
                            style={{
                              background: "#080b12",
                              padding: 10,
                              borderRadius: 7,
                              minWidth: 0,
                            }}
                          >
                            <div style={{ ...smallLabel, marginBottom: 8 }}>
                              {heading as string}
                            </div>
                            <pre
                              style={{
                                whiteSpace: "pre-wrap",
                                overflowWrap: "anywhere",
                                color: "#94a3b8",
                                fontSize: 9,
                                lineHeight: 1.6,
                                margin: 0,
                              }}
                            >
                              {JSON.stringify(values, null, 2)}
                            </pre>
                          </div>
                        ))}
                      </div>
                    </details>
                  ))}
                </div>
              )}
            </div>

            <div style={panelCard}>
              <div style={{ fontSize: 13, fontWeight: 800, marginBottom: 5 }}>
                Model Registry
              </div>
              <div
                style={{
                  color: "#64748b",
                  fontSize: 10,
                  marginBottom: 15,
                }}
              >
                Registered models and their version history
              </div>

              {registryMessage && (
                <div style={{
                  padding: 10,
                  marginBottom: 12,
                  borderRadius: 7,
                  background: "rgba(6,95,70,0.18)",
                  border: "1px solid #065f46",
                  color: "#6ee7b7",
                  fontSize: 10,
                }}>
                  {registryMessage}
                </div>
              )}

              {registryError && (
                <div style={{
                  padding: 10,
                  marginBottom: 12,
                  borderRadius: 7,
                  background: "rgba(127,29,29,0.18)",
                  border: "1px solid #7f1d1d",
                  color: "#fca5a5",
                  fontSize: 10,
                }}>
                  {registryError}
                </div>
              )}

              {models.length === 0 ? (
                <div style={{
                  padding: "25px 10px",
                  textAlign: "center",
                  color: "#64748b",
                  fontSize: 11,
                }}>
                  No registered models yet. Train and register a model in Model Studio.
                </div>
              ) : (
                <div style={{ display: "grid", gap: 9 }}>
                  {models.map((model) => {
                    const isExpanded = expandedModel === model.name;

                    const aliases = modelDetails?.name === model.name
                      ? modelDetails.aliases || {}
                      : {};

                    const modelTags = modelDetails?.name === model.name
                      ? modelDetails.tags || {}
                      : {};

                    const fieldStyle: React.CSSProperties = {
                      width: "100%",
                      boxSizing: "border-box",
                      background: "#080b12",
                      border: "1px solid #334155",
                      borderRadius: 6,
                      color: "#cbd5e1",
                      padding: "8px 9px",
                      fontSize: 10,
                    };

                    const actionStyle: React.CSSProperties = {
                      border: "1px solid #334155",
                      borderRadius: 6,
                      background: "#111827",
                      color: "#cbd5e1",
                      padding: "6px 9px",
                      fontSize: 9,
                      fontWeight: 700,
                      cursor: "pointer",
                    };

                    return (
                      <div
                        key={model.name}
                        style={{
                          border: "1px solid #263449",
                          borderRadius: 8,
                          padding: 11,
                          background: "#080b12",
                        }}
                      >
                        <button
                          onClick={() => void handleModelClick(model.name)}
                          style={{
                            display: "flex",
                            justifyContent: "space-between",
                            alignItems: "center",
                            gap: 10,
                            width: "100%",
                            border: 0,
                            padding: 0,
                            background: "transparent",
                            color: "#67e8f9",
                            textAlign: "left",
                            fontWeight: 700,
                            fontSize: 11,
                            cursor: "pointer",
                          }}
                        >
                          <span style={{ overflowWrap: "anywhere" }}>
                            {model.name}
                          </span>
                          <span style={{ color: "#64748b" }}>
                            {isExpanded ? "\u2212" : "+"}
                          </span>
                        </button>

                        <div style={{
                          color: "#64748b",
                          fontSize: 10,
                          marginTop: 7,
                        }}>
                          {model.latest_versions?.length || 0} latest version(s)
                        </div>

                        {isExpanded && (
                          <div style={{
                            marginTop: 13,
                            borderTop: "1px solid #1e293b",
                            paddingTop: 12,
                            display: "grid",
                            gap: 15,
                          }}>
                            {versionsLoading ? (
                              <div style={{ color: "#94a3b8", fontSize: 10 }}>
                                Loading model details...
                              </div>
                            ) : versionError ? (
                              <div style={{ color: "#fca5a5", fontSize: 10 }}>
                                {versionError}
                              </div>
                            ) : modelDetails ? (
                              <>
                                {/* Model description */}
                                <div>
                                  <div style={{
                                    ...smallLabel,
                                    marginBottom: 8,
                                  }}>
                                    MODEL DESCRIPTION
                                  </div>

                                  <textarea
                                    value={modelDescriptionDraft}
                                    onChange={(event) =>
                                      setModelDescriptionDraft(event.target.value)
                                    }
                                    rows={3}
                                    maxLength={5000}
                                    placeholder="Describe this registered model..."
                                    style={{
                                      ...fieldStyle,
                                      resize: "vertical",
                                    }}
                                  />

                                  <button
                                    disabled={!!registryBusy}
                                    onClick={() => void saveModelDescription()}
                                    style={{
                                      ...actionStyle,
                                      marginTop: 7,
                                      color: "#67e8f9",
                                      opacity: registryBusy ? 0.5 : 1,
                                    }}
                                  >
                                    {registryBusy === "model-description"
                                      ? "Saving..."
                                      : "Save description"}
                                  </button>
                                </div>

                                {/* Model aliases */}
                                <div>
                                  <div style={{
                                    ...smallLabel,
                                    marginBottom: 8,
                                  }}>
                                    MODEL ALIASES
                                  </div>

                                  <div style={{
                                    display: "grid",
                                    gridTemplateColumns:
                                      "repeat(auto-fit, minmax(120px, 1fr))",
                                    gap: 8,
                                  }}>
                                    {(["candidate", "champion"] as const).map(
                                      (alias) => (
                                        <div
                                          key={alias}
                                          style={{
                                            background: "#111827",
                                            borderRadius: 7,
                                            padding: 9,
                                            border: "1px solid #263449",
                                          }}
                                        >
                                          <div style={{
                                            color: alias === "champion"
                                              ? "#fbbf24"
                                              : "#67e8f9",
                                            fontSize: 9,
                                            fontWeight: 800,
                                            textTransform: "uppercase",
                                          }}>
                                            {alias}
                                          </div>

                                          <div style={{
                                            color: "#e2e8f0",
                                            fontSize: 12,
                                            fontWeight: 700,
                                            marginTop: 5,
                                          }}>
                                            {aliases[alias]
                                              ? `Version ${aliases[alias]}`
                                              : "Not assigned"}
                                          </div>

                                          {aliases[alias] && (
                                            <button
                                              disabled={!!registryBusy}
                                              onClick={() =>
                                                void removeModelAlias(alias)
                                              }
                                              style={{
                                                ...actionStyle,
                                                marginTop: 7,
                                                color: "#fca5a5",
                                              }}
                                            >
                                              Remove alias
                                            </button>
                                          )}
                                        </div>
                                      )
                                    )}
                                  </div>

                                  <div style={{
                                    color: "#64748b",
                                    fontSize: 9,
                                    marginTop: 8,
                                    lineHeight: 1.6,
                                  }}>
                                    Promote by assigning champion to a READY
                                    version. Rollback is performed by assigning
                                    champion to an earlier READY version.
                                  </div>
                                </div>

                                {/* Model tags */}
                                <div>
                                  <div style={{
                                    ...smallLabel,
                                    marginBottom: 8,
                                  }}>
                                    MODEL TAGS
                                  </div>

                                  {Object.entries(modelTags).length === 0 ? (
                                    <div style={{
                                      color: "#64748b",
                                      fontSize: 9,
                                      marginBottom: 8,
                                    }}>
                                      No model tags.
                                    </div>
                                  ) : (
                                    <div style={{
                                      display: "grid",
                                      gap: 5,
                                      marginBottom: 9,
                                    }}>
                                      {Object.entries(modelTags).map(
                                        ([key, value]) => (
                                          <div
                                            key={key}
                                            style={{
                                              display: "flex",
                                              justifyContent: "space-between",
                                              alignItems: "center",
                                              gap: 8,
                                              background: "#111827",
                                              padding: 7,
                                              borderRadius: 5,
                                            }}
                                          >
                                            <div style={{
                                              minWidth: 0,
                                              overflowWrap: "anywhere",
                                              fontSize: 9,
                                              color: "#cbd5e1",
                                            }}>
                                              <strong>{key}</strong>
                                              <span style={{
                                                color: "#64748b",
                                              }}>
                                                {" "}? {value}
                                              </span>
                                            </div>

                                            <button
                                              disabled={!!registryBusy}
                                              onClick={() =>
                                                void deleteModelTag(key)
                                              }
                                              style={{
                                                ...actionStyle,
                                                color: "#fca5a5",
                                                flexShrink: 0,
                                              }}
                                            >
                                              Delete
                                            </button>
                                          </div>
                                        )
                                      )}
                                    </div>
                                  )}

                                  <div style={{
                                    display: "grid",
                                    gridTemplateColumns: "1fr 1fr auto",
                                    gap: 6,
                                  }}>
                                    <input
                                      value={modelTagKey}
                                      onChange={(event) =>
                                        setModelTagKey(event.target.value)
                                      }
                                      placeholder="Tag key"
                                      style={fieldStyle}
                                    />

                                    <input
                                      value={modelTagValue}
                                      onChange={(event) =>
                                        setModelTagValue(event.target.value)
                                      }
                                      placeholder="Tag value"
                                      style={fieldStyle}
                                    />

                                    <button
                                      disabled={!!registryBusy}
                                      onClick={saveModelTag}
                                      style={{
                                        ...actionStyle,
                                        color: "#67e8f9",
                                      }}
                                    >
                                      Add
                                    </button>
                                  </div>
                                </div>

                                {/* Model versions */}
                                <div>
                                  <div style={{
                                    ...smallLabel,
                                    marginBottom: 8,
                                  }}>
                                    MODEL VERSIONS ({versions.length})
                                  </div>

                                  {versions.length === 0 ? (
                                    <div style={{
                                      color: "#64748b",
                                      fontSize: 10,
                                    }}>
                                      No versions found.
                                    </div>
                                  ) : (
                                    <div style={{
                                      display: "grid",
                                      gap: 10,
                                    }}>
                                      {versions.map((version) => {
                                        const versionAliases =
                                          version.aliases || [];

                                        const versionTags =
                                          version.tags || {};

                                        const drafts =
                                          versionTagDrafts[version.version] || {
                                            key: "",
                                            value: "",
                                          };

                                        const isReady =
                                          version.status === "READY";

                                        return (
                                          <div
                                            key={`${version.name}-${version.version}`}
                                            style={{
                                              border: "1px solid #263449",
                                              borderRadius: 7,
                                              padding: 10,
                                              background: "#0b111b",
                                            }}
                                          >
                                            <div style={{
                                              display: "flex",
                                              justifyContent: "space-between",
                                              alignItems: "center",
                                              gap: 8,
                                              flexWrap: "wrap",
                                            }}>
                                              <strong style={{
                                                color: "#e2e8f0",
                                                fontSize: 11,
                                              }}>
                                                Version {version.version}
                                              </strong>

                                              <span style={{
                                                color: isReady
                                                  ? "#34d399"
                                                  : "#fbbf24",
                                                fontSize: 9,
                                                fontWeight: 800,
                                              }}>
                                                {version.status}
                                              </span>
                                            </div>

                                            {versionAliases.length > 0 && (
                                              <div style={{
                                                display: "flex",
                                                gap: 5,
                                                flexWrap: "wrap",
                                                marginTop: 7,
                                              }}>
                                                {versionAliases.map((alias) => (
                                                  <span
                                                    key={alias}
                                                    style={{
                                                      color: alias === "champion"
                                                        ? "#fbbf24"
                                                        : "#67e8f9",
                                                      background: "#172033",
                                                      padding: "3px 6px",
                                                      borderRadius: 4,
                                                      fontSize: 8,
                                                      fontWeight: 800,
                                                    }}
                                                  >
                                                    {alias.toUpperCase()}
                                                  </span>
                                                ))}
                                              </div>
                                            )}

                                            <div style={{
                                              color: "#64748b",
                                              fontSize: 9,
                                              marginTop: 7,
                                              overflowWrap: "anywhere",
                                              lineHeight: 1.6,
                                            }}>
                                              Run: {version.run_id || "Unavailable"}
                                            </div>

                                            {version.creation_timestamp && (
                                              <div style={{
                                                color: "#64748b",
                                                fontSize: 9,
                                                marginTop: 3,
                                              }}>
                                                Created: {formatTrackingDate(
                                                  version.creation_timestamp
                                                )}
                                              </div>
                                            )}

                                            {version.source && (
                                              <div style={{
                                                color: "#64748b",
                                                fontSize: 9,
                                                marginTop: 3,
                                                overflowWrap: "anywhere",
                                              }}>
                                                Source: {version.source}
                                              </div>
                                            )}

                                            {/* Alias assignment controls */}
                                            <div style={{
                                              display: "flex",
                                              flexWrap: "wrap",
                                              gap: 6,
                                              marginTop: 9,
                                            }}>
                                              <button
                                                disabled={!isReady || !!registryBusy}
                                                onClick={() =>
                                                  void assignModelAlias(
                                                    "candidate",
                                                    version.version
                                                  )
                                                }
                                                style={{
                                                  ...actionStyle,
                                                  color: "#67e8f9",
                                                  opacity:
                                                    !isReady || registryBusy
                                                      ? 0.45
                                                      : 1,
                                                }}
                                              >
                                                {registryBusy ===
                                                `candidate-${version.version}`
                                                  ? "Assigning..."
                                                  : "Set candidate"}
                                              </button>

                                              <button
                                                disabled={!isReady || !!registryBusy}
                                                onClick={() =>
                                                  void assignModelAlias(
                                                    "champion",
                                                    version.version
                                                  )
                                                }
                                                style={{
                                                  ...actionStyle,
                                                  color: "#fbbf24",
                                                  opacity:
                                                    !isReady || registryBusy
                                                      ? 0.45
                                                      : 1,
                                                }}
                                              >
                                                {registryBusy ===
                                                `champion-${version.version}`
                                                  ? "Promoting..."
                                                  : aliases.champion === version.version
                                                    ? "Champion active"
                                                    : "Promote / rollback"}
                                              </button>
                                            </div>

                                            {/* Version description */}
                                            <div style={{
                                              borderTop: "1px solid #1e293b",
                                              marginTop: 10,
                                              paddingTop: 9,
                                            }}>
                                              <div style={{
                                                ...smallLabel,
                                                marginBottom: 6,
                                              }}>
                                                VERSION DESCRIPTION
                                              </div>

                                              <textarea
                                                rows={2}
                                                maxLength={5000}
                                                value={
                                                  versionDescriptionDrafts[
                                                    version.version
                                                  ] ?? version.description ?? ""
                                                }
                                                onChange={(event) =>
                                                  setVersionDescriptionDrafts(
                                                    (current) => ({
                                                      ...current,
                                                      [version.version]:
                                                        event.target.value,
                                                    })
                                                  )
                                                }
                                                placeholder="Describe this version..."
                                                style={{
                                                  ...fieldStyle,
                                                  resize: "vertical",
                                                }}
                                              />

                                              <button
                                                disabled={!!registryBusy}
                                                onClick={() =>
                                                  void saveVersionDescription(
                                                    version.version
                                                  )
                                                }
                                                style={{
                                                  ...actionStyle,
                                                  marginTop: 6,
                                                }}
                                              >
                                                Save version description
                                              </button>
                                            </div>

                                            {/* Version tags */}
                                            <div style={{
                                              borderTop: "1px solid #1e293b",
                                              marginTop: 10,
                                              paddingTop: 9,
                                            }}>
                                              <div style={{
                                                ...smallLabel,
                                                marginBottom: 6,
                                              }}>
                                                VERSION TAGS
                                              </div>

                                              {Object.entries(versionTags).map(
                                                ([key, value]) => (
                                                  <div
                                                    key={key}
                                                    style={{
                                                      display: "flex",
                                                      justifyContent: "space-between",
                                                      alignItems: "center",
                                                      gap: 7,
                                                      marginBottom: 5,
                                                      fontSize: 9,
                                                      color: "#cbd5e1",
                                                    }}
                                                  >
                                                    <span style={{
                                                      overflowWrap: "anywhere",
                                                    }}>
                                                      <strong>{key}</strong>: {value}
                                                    </span>

                                                    <button
                                                      disabled={!!registryBusy}
                                                      onClick={() =>
                                                        void deleteVersionTag(
                                                          version.version,
                                                          key
                                                        )
                                                      }
                                                      style={{
                                                        ...actionStyle,
                                                        color: "#fca5a5",
                                                        flexShrink: 0,
                                                      }}
                                                    >
                                                      Delete
                                                    </button>
                                                  </div>
                                                )
                                              )}

                                              <div style={{
                                                display: "grid",
                                                gridTemplateColumns: "1fr 1fr auto",
                                                gap: 6,
                                                marginTop: 7,
                                              }}>
                                                <input
                                                  value={drafts.key}
                                                  onChange={(event) =>
                                                    setVersionTagDrafts(
                                                      (current) => ({
                                                        ...current,
                                                        [version.version]: {
                                                          ...drafts,
                                                          key: event.target.value,
                                                        },
                                                      })
                                                    )
                                                  }
                                                  placeholder="Tag key"
                                                  style={fieldStyle}
                                                />

                                                <input
                                                  value={drafts.value}
                                                  onChange={(event) =>
                                                    setVersionTagDrafts(
                                                      (current) => ({
                                                        ...current,
                                                        [version.version]: {
                                                          ...drafts,
                                                          value: event.target.value,
                                                        },
                                                      })
                                                    )
                                                  }
                                                  placeholder="Tag value"
                                                  style={fieldStyle}
                                                />

                                                <button
                                                  disabled={!!registryBusy}
                                                  onClick={() =>
                                                    saveVersionTag(
                                                      version.version,
                                                      drafts.key,
                                                      drafts.value
                                                    )
                                                  }
                                                  style={{
                                                    ...actionStyle,
                                                    color: "#67e8f9",
                                                  }}
                                                >
                                                  Add
                                                </button>
                                              </div>
                                            </div>
                                          </div>
                                        );
                                      })}
                                    </div>
                                  )}
                                </div>
                              </>
                            ) : (
                              <div style={{
                                color: "#64748b",
                                fontSize: 10,
                              }}>
                                Select this model to load its registry details.
                              </div>
                            )}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          </div>
        </>
      )}
    </section>
  );
}

export default function ModelStudioPage() {
  return (
    <>
      <ReactFlowProvider>
        <ModelStudioEditor />
      </ReactFlowProvider>
      <ExperimentTrackingPanel />
      <DeploymentManager />
    </>
  );
}
