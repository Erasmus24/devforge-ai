
"use client";

import {
  useCallback,
  useEffect,
  useMemo,
  useState,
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
  BackgroundVariant,
  type Node,
  type Edge,
  type Connection,
  type NodeProps,
} from "@xyflow/react";

import "@xyflow/react/dist/style.css";

const API_URL =
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

type WorkflowNodeData = {
  label: string;
  description: string;
  category: string;
  icon: string;
  color: string;
  prompt?: string;
  condition_value?: string;
};

type WorkflowNode = Node<WorkflowNodeData>;

type WorkflowSummary = {
  workflow_id: string;
  name: string;
  node_count: number;
  edge_count: number;
  created_at: string;
  updated_at: string;
};

type WorkflowDetail = {
  workflow_id: string;
  name: string;
  nodes: WorkflowNode[];
  edges: Edge[];
  created_at: string;
  updated_at: string;
};

type NodeExecutionResult = {
  node_id: string;
  node_type: string;
  status: string;
  output: string;
  duration_seconds: number;
  error: string | null;
  selected_branch?: "true" | "false" | null;
  skip_reason?: string | null;
};

type WorkflowExecution = {
  execution_id: string;
  workflow_id: string;
  status: string;
  output: string;
  node_results: NodeExecutionResult[];
  error: string | null;
  duration_seconds: number;
};

type WorkflowRun = {
  execution_id: string;
  workflow_id: string;
  status: string;
  input: string;
  output: string;
  node_results: NodeExecutionResult[];
  error: string | null;
  duration_seconds: number;
  started_at: string;
  completed_at: string;
};

const initialNodes: WorkflowNode[] = [
  {
    id: "start-1",
    type: "workflow",
    position: { x: 100, y: 180 },
    data: {
      label: "Start",
      description: "Workflow entry point",
      category: "trigger",
      icon: "START",
      color: "#22d3ee",
    },
  },
  {
    id: "coding-1",
    type: "workflow",
    position: { x: 400, y: 180 },
    data: {
      label: "Coding Agent",
      description: "Generate and improve code",
      category: "coding",
      icon: "</>",
      color: "#22d3ee",
      prompt: "Generate clean, maintainable code for the following request.",
    },
  },
  {
    id: "testing-1",
    type: "workflow",
    position: { x: 700, y: 180 },
    data: {
      label: "Testing Agent",
      description: "Generate and validate tests",
      category: "testing",
      icon: "TEST",
      color: "#a78bfa",
      prompt: "Analyse the supplied code and generate appropriate tests.",
    },
  },
  {
    id: "output-1",
    type: "workflow",
    position: { x: 1000, y: 180 },
    data: {
      label: "Output",
      description: "Return workflow results",
      category: "output",
      icon: "OUT",
      color: "#34d399",
    },
  },
];

const initialEdges: Edge[] = [
  {
    id: "edge-start-coding",
    source: "start-1",
    target: "coding-1",
    animated: true,
    style: { stroke: "#22d3ee", strokeWidth: 2 },
  },
  {
    id: "edge-coding-testing",
    source: "coding-1",
    target: "testing-1",
    animated: true,
    style: { stroke: "#22d3ee", strokeWidth: 2 },
  },
  {
    id: "edge-testing-output",
    source: "testing-1",
    target: "output-1",
    animated: true,
    style: { stroke: "#22d3ee", strokeWidth: 2 },
  },
];

const nodeLibrary = [
  {
    type: "trigger",
    label: "Start",
    description: "Start a workflow",
    icon: "START",
    color: "#22d3ee",
  },
  {
    type: "gemini",
    label: "Gemini AI",
    description: "Generate AI responses",
    icon: "AI",
    color: "#60a5fa",
  },
  {
    type: "coding",
    label: "Coding Agent",
    description: "Generate and improve code",
    icon: "</>",
    color: "#22d3ee",
  },
  {
    type: "debugging",
    label: "Debugging Agent",
    description: "Find and fix bugs",
    icon: "BUG",
    color: "#f59e0b",
  },
  {
    type: "testing",
    label: "Testing Agent",
    description: "Generate software tests",
    icon: "TEST",
    color: "#a78bfa",
  },
  {
    type: "review",
    label: "Code Review",
    description: "Review code quality",
    icon: "REVIEW",
    color: "#f472b6",
  },
  {
    type: "condition",
    label: "Condition",
    description: "Check for matching text",
    icon: "IF",
    color: "#fbbf24",
  },
  {
    type: "output",
    label: "Output",
    description: "Return workflow results",
    icon: "OUT",
    color: "#34d399",
  },
];

async function apiRequest<T>(
  path: string,
  options: RequestInit = {}
): Promise<T> {
  const response = await fetch(`${API_URL}${path}`, {
    ...options,
    headers: {
      "Content-Type": "application/json",
      ...options.headers,
    },
  });

  if (!response.ok) {
    let message = `Request failed (${response.status}).`;

    try {
      const errorData = await response.json();
      message = errorData.detail || message;
    } catch {
      // Keep the fallback message.
    }

    throw new Error(message);
  }

  return response.json() as Promise<T>;
}

function WorkflowNodeCard({
  data,
  selected,
}: NodeProps<WorkflowNode>) {
  return (
    <div
      className={`relative min-w-[190px] rounded-xl border bg-[#111722] shadow-xl transition ${
        selected
          ? "border-cyan-400 shadow-cyan-500/20"
          : "border-white/10"
      }`}
    >
      {data.category !== "trigger" && (
        <Handle
          type="target"
          position={Position.Left}
          className="!h-3 !w-3 !border-2 !border-[#080b12] !bg-cyan-400"
        />
      )}

      <div className="flex items-center gap-3 p-3">
        <div
          className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg text-sm font-semibold"
          style={{
            color: data.color,
            backgroundColor: `${data.color}18`,
            border: `1px solid ${data.color}35`,
          }}
        >
          {data.icon}
        </div>

        <div className="min-w-0">
          <p className="text-sm font-semibold text-slate-100">
            {data.label}
          </p>
          <p className="mt-1 text-[10px] text-slate-500">
            {data.category.toUpperCase()}
          </p>
        </div>

        <span className="ml-auto h-2 w-2 rounded-full bg-emerald-400" />
      </div>

      <div className="border-t border-white/5 px-3 py-2">
        <p className="text-[10px] text-slate-500">
          {data.description}
        </p>
      </div>

      {data.category === "condition" ? (
        <>
          <Handle
            type="source"
            position={Position.Right}
            id="true"
            style={{ top: "38%" }}
            className="!h-3 !w-3 !border-2 !border-[#080b12] !bg-emerald-400"
          />
          <Handle
            type="source"
            position={Position.Right}
            id="false"
            style={{ top: "68%" }}
            className="!h-3 !w-3 !border-2 !border-[#080b12] !bg-rose-400"
          />
          <span className="pointer-events-none absolute -right-11 top-[calc(38%-6px)] text-[9px] font-bold text-emerald-400">
            TRUE
          </span>
          <span className="pointer-events-none absolute -right-11 top-[calc(68%-6px)] text-[9px] font-bold text-rose-400">
            FALSE
          </span>
        </>
      ) : data.category !== "output" ? (
        <Handle
          type="source"
          position={Position.Right}
          className="!h-3 !w-3 !border-2 !border-[#080b12] !bg-cyan-400"
        />
      ) : null}
    </div>
  );
}

const nodeTypes = {
  workflow: WorkflowNodeCard,
};

function WorkflowEditor() {
  const [nodes, setNodes, onNodesChange] =
    useNodesState<WorkflowNode>(initialNodes);

  const [edges, setEdges, onEdgesChange] =
    useEdgesState<Edge>(initialEdges);

  const [selectedNode, setSelectedNode] =
    useState<string | null>(null);

  const [workflowName, setWorkflowName] =
    useState("My AI Workflow");

  const [workflowId, setWorkflowId] =
    useState<string | null>(null);

  const [savedWorkflows, setSavedWorkflows] =
    useState<WorkflowSummary[]>([]);

  const [selectedSavedWorkflow, setSelectedSavedWorkflow] =
    useState("");

  const [workflowInput, setWorkflowInput] =
    useState("Build a simple Python calculator with addition and subtraction.");

  const [execution, setExecution] =
    useState<WorkflowExecution | null>(null);

  const [runHistory, setRunHistory] =
    useState<WorkflowRun[]>([]);

  const [notification, setNotification] =
    useState("");

  const [isSaving, setIsSaving] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [isRunning, setIsRunning] = useState(false);
  const [isLoadingHistory, setIsLoadingHistory] =
    useState(false);

  const { screenToFlowPosition, fitView } = useReactFlow();

  const selectedNodeData = useMemo(
    () => nodes.find((node) => node.id === selectedNode),
    [nodes, selectedNode]
  );

  const notify = useCallback((message: string) => {
    setNotification(message);
  }, []);

  const refreshWorkflows = useCallback(async () => {
    try {
      const result = await apiRequest<{
        workflows: WorkflowSummary[];
        total_workflows: number;
      }>("/api/ai/workflows");

      setSavedWorkflows(result.workflows || []);
    } catch (error) {
      notify(
        error instanceof Error
          ? `Could not load workflows: ${error.message}`
          : "Could not load saved workflows."
      );
    }
  }, [notify]);

  useEffect(() => {
    void refreshWorkflows();
  }, [refreshWorkflows]);

  const onConnect = useCallback(
    (connection: Connection) => {
      setEdges((currentEdges) =>
        addEdge(
          {
            ...connection,
            animated: true,
            style: {
              stroke: "#22d3ee",
              strokeWidth: 2,
            },
          },
          currentEdges
        )
      );
    },
    [setEdges]
  );

  function handleDragStart(
    event: DragEvent<HTMLDivElement>,
    nodeType: string
  ) {
    event.dataTransfer.setData(
      "application/devforge-node",
      nodeType
    );

    event.dataTransfer.effectAllowed = "move";
  }

  function handleDragOver(
    event: DragEvent<HTMLDivElement>
  ) {
    event.preventDefault();
    event.dataTransfer.dropEffect = "move";
  }

  function handleDrop(
    event: DragEvent<HTMLDivElement>
  ) {
    event.preventDefault();

    const nodeType = event.dataTransfer.getData(
      "application/devforge-node"
    );

    const template = nodeLibrary.find(
      (item) => item.type === nodeType
    );

    if (!template) return;

    const position = screenToFlowPosition({
      x: event.clientX,
      y: event.clientY,
    });

    const newNode: WorkflowNode = {
      id: `${nodeType}-${Date.now()}`,
      type: "workflow",
      position,
      data: {
        label: template.label,
        description: template.description,
        category: template.type,
        icon: template.icon,
        color: template.color,
        prompt: "",
        condition_value: "",
      },
    };

    setNodes((currentNodes) => [
      ...currentNodes,
      newNode,
    ]);

    setSelectedNode(newNode.id);
  }

  function updateSelectedNode(
    field: keyof WorkflowNodeData,
    value: string
  ) {
    if (!selectedNode) return;

    setNodes((currentNodes) =>
      currentNodes.map((node) =>
        node.id === selectedNode
          ? {
              ...node,
              data: {
                ...node.data,
                [field]: value,
              },
            }
          : node
      )
    );
  }

  async function saveWorkflow() {
    if (!workflowName.trim()) {
      notify("Please enter a workflow name.");
      return;
    }

    if (nodes.length < 2) {
      notify("A workflow must contain at least two nodes.");
      return;
    }

    setIsSaving(true);

    try {
      const payload = {
        name: workflowName.trim(),
        nodes,
        edges,
      };

      let saved: WorkflowDetail;

      if (workflowId) {
        saved = await apiRequest<WorkflowDetail>(
          `/api/ai/workflows/${workflowId}`,
          {
            method: "PUT",
            body: JSON.stringify(payload),
          }
        );
      } else {
        saved = await apiRequest<WorkflowDetail>(
          "/api/ai/workflows",
          {
            method: "POST",
            body: JSON.stringify(payload),
          }
        );
      }

      setWorkflowId(saved.workflow_id);
      setWorkflowName(saved.name);
      setSelectedSavedWorkflow(saved.workflow_id);

      await refreshWorkflows();

      notify("Workflow saved successfully to DevForge AI.");
    } catch (error) {
      notify(
        error instanceof Error
          ? `Save failed: ${error.message}`
          : "Unable to save workflow."
      );
    } finally {
      setIsSaving(false);
    }
  }

  async function loadWorkflow() {
    if (!selectedSavedWorkflow) {
      notify("Select a saved workflow first.");
      return;
    }

    setIsLoading(true);

    try {
      const saved = await apiRequest<WorkflowDetail>(
        `/api/ai/workflows/${selectedSavedWorkflow}`
      );

      setWorkflowId(saved.workflow_id);
      setWorkflowName(saved.name);
      setNodes(saved.nodes);
      setEdges(saved.edges);
      setSelectedNode(null);
      setExecution(null);
      setRunHistory([]);

      notify(`Loaded "${saved.name}" successfully.`);

      window.setTimeout(() => {
        fitView({ padding: 0.2 });
      }, 100);
    } catch (error) {
      notify(
        error instanceof Error
          ? `Load failed: ${error.message}`
          : "Unable to load workflow."
      );
    } finally {
      setIsLoading(false);
    }
  }

  async function runWorkflow() {
    if (!workflowId) {
      notify("Save your workflow before running it.");
      return;
    }

    if (!workflowInput.trim()) {
      notify("Enter some workflow input first.");
      return;
    }

    setIsRunning(true);
    setExecution(null);

    try {
      const result = await apiRequest<WorkflowExecution>(
        `/api/ai/workflows/${workflowId}/execute`,
        {
          method: "POST",
          body: JSON.stringify({
            input: workflowInput,
          }),
        }
      );

      setExecution(result);

      if (result.status === "completed") {
        notify("Workflow execution completed successfully.");
      } else {
        notify(
          result.error || "Workflow execution failed."
        );
      }

      await loadRunHistory(workflowId);
    } catch (error) {
      notify(
        error instanceof Error
          ? `Execution failed: ${error.message}`
          : "Workflow execution failed."
      );
    } finally {
      setIsRunning(false);
    }
  }

  async function loadRunHistory(
    id: string = workflowId || ""
  ) {
    if (!id) return;

    setIsLoadingHistory(true);

    try {
      const result = await apiRequest<{
        workflow_id: string;
        runs: WorkflowRun[];
        total_runs: number;
      }>(`/api/ai/workflows/${id}/runs`);

      setRunHistory(result.runs || []);
    } catch (error) {
      notify(
        error instanceof Error
          ? `Could not load run history: ${error.message}`
          : "Could not load execution history."
      );
    } finally {
      setIsLoadingHistory(false);
    }
  }

  function showPreviousRun(run: WorkflowRun) {
    setExecution({
      execution_id: run.execution_id,
      workflow_id: run.workflow_id,
      status: run.status,
      output: run.output,
      node_results: run.node_results,
      error: run.error,
      duration_seconds: run.duration_seconds,
    });
  }

  function deleteSelectedNode() {
    if (!selectedNode) return;

    setNodes((currentNodes) =>
      currentNodes.filter(
        (node) => node.id !== selectedNode
      )
    );

    setEdges((currentEdges) =>
      currentEdges.filter(
        (edge) =>
          edge.source !== selectedNode &&
          edge.target !== selectedNode
      )
    );

    setSelectedNode(null);
  }

  function clearWorkflow() {
    setNodes([]);
    setEdges([]);
    setSelectedNode(null);
    setWorkflowId(null);
    setExecution(null);
    setRunHistory([]);
    setWorkflowName("My AI Workflow");
    notify("Canvas cleared. Save it as a new workflow when ready.");
  }

  return (
    <main className="flex h-screen flex-col overflow-hidden bg-[#080b12] text-slate-100">
      {/* TOP TOOLBAR */}
      <header className="z-10 flex min-h-16 flex-wrap items-center justify-between gap-3 border-b border-white/10 bg-[#0b0f18] px-4 py-3 md:px-6">
        <div className="flex items-center gap-3">
          <a
            href="/"
            className="inline-flex shrink-0 items-center gap-2 rounded-lg border border-cyan-400/20 bg-cyan-400/10 px-3 py-2 text-xs font-semibold text-cyan-300 transition hover:bg-cyan-400/20"
          >
            &larr; Back to Home
          </a>

          <div>
            <h1 className="text-sm font-semibold text-cyan-300">
              DevForge AI
            </h1>
            <p className="text-[10px] text-slate-500">
              Workflow Builder
            </p>
          </div>

          <div className="mx-2 hidden h-8 w-px bg-white/10 sm:block" />

          <input
            value={workflowName}
            onChange={(event) =>
              setWorkflowName(event.target.value)
            }
            aria-label="Workflow name"
            className="w-36 rounded-lg border border-transparent bg-transparent px-2 py-2 text-sm font-medium outline-none hover:border-white/10 focus:border-cyan-400/30 sm:w-48"
          />
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span className="hidden text-[10px] text-slate-500 sm:inline">
            {nodes.length} NODES | {edges.length} CONNECTIONS
          </span>

          <button
            onClick={() => fitView({ padding: 0.2 })}
            className="rounded-lg border border-white/10 px-3 py-2 text-xs text-slate-300 transition hover:border-cyan-400/30 hover:text-cyan-300"
          >
            Fit view
          </button>

          <button
            onClick={clearWorkflow}
            className="rounded-lg border border-white/10 px-3 py-2 text-xs text-slate-400 transition hover:border-red-400/30 hover:text-red-300"
          >
            Clear
          </button>

          <button
            onClick={saveWorkflow}
            disabled={isSaving}
            className="rounded-lg border border-cyan-400/30 bg-cyan-400/10 px-4 py-2 text-xs font-semibold text-cyan-300 transition hover:bg-cyan-400/20 disabled:opacity-50"
          >
            {isSaving ? "Saving..." : "Save workflow"}
          </button>

          <button
            onClick={runWorkflow}
            disabled={isRunning || !workflowId}
            title={
              !workflowId
                ? "Save the workflow before running it."
                : "Execute workflow"
            }
            className="rounded-lg bg-cyan-400 px-4 py-2 text-xs font-semibold text-slate-950 transition hover:bg-cyan-300 disabled:cursor-not-allowed disabled:opacity-40"
          >
            {isRunning ? "Running..." : "Run workflow"}
          </button>
        </div>
      </header>

      {/* NOTIFICATIONS */}
      {notification && (
        <div className="absolute right-5 top-20 z-50 max-w-sm rounded-lg border border-cyan-400/20 bg-[#111722] px-4 py-3 text-xs text-cyan-300 shadow-xl">
          {notification}
        </div>
      )}

      {/* SAVED WORKFLOWS */}
      <div className="flex flex-wrap items-center gap-3 border-b border-white/10 bg-[#0b0f18] px-4 py-3 md:px-6">
        <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-500">
          Saved workflows
        </span>

        <select
          value={selectedSavedWorkflow}
          onChange={(event) =>
            setSelectedSavedWorkflow(event.target.value)
          }
          className="max-w-xs rounded-lg border border-white/10 bg-[#080b12] px-3 py-2 text-xs text-slate-300 outline-none focus:border-cyan-400/40"
        >
          <option value="">Select a workflow...</option>
          {savedWorkflows.map((workflow) => (
            <option
              key={workflow.workflow_id}
              value={workflow.workflow_id}
            >
              {workflow.name}
            </option>
          ))}
        </select>

        <button
          onClick={loadWorkflow}
          disabled={!selectedSavedWorkflow || isLoading}
          className="rounded-lg border border-white/10 px-3 py-2 text-xs text-slate-300 hover:border-cyan-400/30 hover:text-cyan-300 disabled:opacity-40"
        >
          {isLoading ? "Loading..." : "Load"}
        </button>

        <button
          onClick={() => refreshWorkflows()}
          className="rounded-lg border border-white/10 px-3 py-2 text-xs text-slate-400 hover:text-cyan-300"
        >
          Refresh
        </button>

        <span className="ml-auto text-[10px] text-slate-500">
          {workflowId
            ? `Saved ID: ${workflowId.slice(0, 8)}...`
            : "Unsaved workflow"}
        </span>
      </div>

      {/* EXECUTION INPUT */}
      <div className="flex flex-wrap items-end gap-3 border-b border-white/10 bg-[#0b0f18] px-4 py-3 md:px-6">
        <div className="min-w-[240px] flex-1">
          <label
            htmlFor="workflow-input"
            className="mb-2 block text-[10px] font-semibold uppercase tracking-wider text-slate-400"
          >
            Workflow input
          </label>

          <textarea
            id="workflow-input"
            rows={2}
            value={workflowInput}
            onChange={(event) =>
              setWorkflowInput(event.target.value)
            }
            placeholder="Describe what you want the workflow to do..."
            className="w-full resize-y rounded-lg border border-white/10 bg-[#080b12] px-3 py-2 text-xs leading-5 text-slate-300 outline-none focus:border-cyan-400/40"
          />
        </div>

        <div className="pb-1 text-[10px] text-slate-500">
          Backend:{" "}
          <span className="text-emerald-400">
            {API_URL}
          </span>
        </div>
      </div>

      {/* MAIN EDITOR */}
      <div className="flex min-h-0 flex-1">
        {/* NODE LIBRARY */}
        <aside className="z-10 hidden w-64 shrink-0 flex-col border-r border-white/10 bg-[#0b0f18] p-4 lg:flex">
          <div className="mb-5">
            <h2 className="text-xs font-semibold uppercase tracking-[0.18em] text-slate-300">
              Node library
            </h2>
            <p className="mt-2 text-[11px] leading-5 text-slate-500">
              Drag components onto the canvas to build your workflow.
            </p>
          </div>

          <div className="space-y-2 overflow-y-auto">
            {nodeLibrary.map((item) => (
              <div
                key={item.type}
                draggable
                onDragStart={(event) =>
                  handleDragStart(event, item.type)
                }
                className="group flex cursor-grab items-center gap-3 rounded-xl border border-white/5 bg-white/[0.025] p-3 transition hover:border-cyan-400/30 hover:bg-cyan-400/[0.05] active:cursor-grabbing"
              >
                <div
                  className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg text-sm font-semibold"
                  style={{
                    color: item.color,
                    backgroundColor: `${item.color}18`,
                  }}
                >
                  {item.icon}
                </div>

                <div className="min-w-0">
                  <p className="text-xs font-medium text-slate-200 group-hover:text-cyan-300">
                    {item.label}
                  </p>
                  <p className="mt-1 text-[10px] text-slate-500">
                    {item.description}
                  </p>
                </div>
              </div>
            ))}
          </div>

          <div className="mt-auto rounded-xl border border-cyan-400/10 bg-cyan-400/[0.035] p-3">
            <p className="text-[11px] font-medium text-cyan-300">
              Workflow tip
            </p>
            <p className="mt-2 text-[10px] leading-5 text-slate-500">
              Connect the output handle of one node to the input handle of another node.
            </p>
          </div>
        </aside>

        {/* CANVAS */}
        <section
          className="relative min-w-0 flex-1 bg-[#080b12]"
          onDragOver={handleDragOver}
          onDrop={handleDrop}
        >
          <div className="pointer-events-none absolute left-5 top-5 z-10">
            <p className="text-xs font-medium text-slate-300">
              Workflow canvas
            </p>
            <p className="mt-1 text-[10px] text-slate-600">
              Design your AI automation
            </p>
          </div>

          <ReactFlow
            nodes={nodes}
            edges={edges}
            nodeTypes={nodeTypes}
            onNodesChange={onNodesChange}
            onEdgesChange={onEdgesChange}
            onConnect={onConnect}
            onNodeClick={(_, node) =>
              setSelectedNode(node.id)
            }
            onPaneClick={() => setSelectedNode(null)}
            fitView
            fitViewOptions={{ padding: 0.2 }}
            deleteKeyCode={["Backspace", "Delete"]}
            className="bg-[#080b12]"
            defaultEdgeOptions={{
              animated: true,
              style: {
                stroke: "#22d3ee",
                strokeWidth: 2,
              },
            }}
          >
            <Background
              variant={BackgroundVariant.Dots}
              gap={22}
              size={1}
              color="#263344"
            />

            <Controls
              position="bottom-left"
              className="!overflow-hidden !rounded-lg !border !border-white/10 !bg-[#111722] !shadow-xl"
            />

            <MiniMap
              position="bottom-right"
              nodeColor={(node) =>
                (node.data as WorkflowNodeData).color || "#22d3ee"
              }
              maskColor="rgba(8, 11, 18, 0.75)"
              className="!border !border-white/10 !bg-[#111722]"
            />
          </ReactFlow>

          {nodes.length === 0 && (
            <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
              <div className="text-center">
                <div className="mb-3 text-4xl text-cyan-400/50">
                  []
                </div>
                <p className="text-sm font-medium text-slate-300">
                  Your canvas is empty
                </p>
                <p className="mt-2 text-xs text-slate-500">
                  Drag nodes from the library to begin.
                </p>
              </div>
            </div>
          )}
        </section>

        {/* NODE CONFIGURATION */}
        <aside className="hidden w-80 shrink-0 flex-col overflow-y-auto border-l border-white/10 bg-[#0b0f18] p-4 xl:flex">
          <div className="mb-6">
            <h2 className="text-xs font-semibold uppercase tracking-[0.18em] text-slate-300">
              Configuration
            </h2>
            <p className="mt-2 text-[11px] text-slate-500">
              Configure the selected workflow component.
            </p>
          </div>

          {selectedNodeData ? (
            <div className="space-y-5">
              <div className="flex items-center gap-3 rounded-xl border border-cyan-400/15 bg-cyan-400/[0.04] p-3">
                <div
                  className="flex h-10 w-10 items-center justify-center rounded-lg text-sm font-semibold"
                  style={{
                    color: selectedNodeData.data.color,
                    backgroundColor: `${selectedNodeData.data.color}18`,
                  }}
                >
                  {selectedNodeData.data.icon}
                </div>

                <div>
                  <p className="text-xs font-semibold text-slate-200">
                    {selectedNodeData.data.label}
                  </p>
                  <p className="mt-1 text-[10px] uppercase text-slate-500">
                    {selectedNodeData.data.category}
                  </p>
                </div>
              </div>

              <div>
                <label className="mb-2 block text-[11px] font-medium text-slate-400">
                  Node name
                </label>
                <input
                  value={selectedNodeData.data.label}
                  onChange={(event) =>
                    updateSelectedNode("label", event.target.value)
                  }
                  className="w-full rounded-lg border border-white/10 bg-[#080b12] px-3 py-2 text-xs text-slate-200 outline-none focus:border-cyan-400/40"
                />
              </div>

              <div>
                <label className="mb-2 block text-[11px] font-medium text-slate-400">
                  Description
                </label>
                <textarea
                  rows={3}
                  value={selectedNodeData.data.description}
                  onChange={(event) =>
                    updateSelectedNode(
                      "description",
                      event.target.value
                    )
                  }
                  className="w-full resize-none rounded-lg border border-white/10 bg-[#080b12] px-3 py-2 text-xs leading-5 text-slate-300 outline-none focus:border-cyan-400/40"
                />
              </div>

              {[
                "gemini",
                "coding",
                "debugging",
                "testing",
                "review",
              ].includes(selectedNodeData.data.category) && (
                <div>
                  <label className="mb-2 block text-[11px] font-medium text-slate-400">
                    Agent instructions / prompt
                  </label>
                  <textarea
                    rows={6}
                    value={selectedNodeData.data.prompt || ""}
                    onChange={(event) =>
                      updateSelectedNode("prompt", event.target.value)
                    }
                    placeholder="Enter instructions for this AI node..."
                    className="w-full resize-y rounded-lg border border-white/10 bg-[#080b12] px-3 py-2 text-xs leading-5 text-slate-300 outline-none focus:border-cyan-400/40"
                  />
                  <p className="mt-2 text-[10px] leading-4 text-slate-500">
                    These instructions are combined with the input received from the previous node.
                  </p>
                </div>
              )}

              {selectedNodeData.data.category === "condition" && (
                <div>
                  <label className="mb-2 block text-[11px] font-medium text-slate-400">
                    Required matching text
                  </label>
                  <input
                    value={
                      selectedNodeData.data.condition_value || ""
                    }
                    onChange={(event) =>
                      updateSelectedNode(
                        "condition_value",
                        event.target.value
                      )
                    }
                    placeholder="Enter text to search for..."
                    className="w-full rounded-lg border border-white/10 bg-[#080b12] px-3 py-2 text-xs text-slate-200 outline-none focus:border-cyan-400/40"
                  />
                  <p className="mt-2 text-[10px] leading-4 text-amber-400/80">
                    Checks whether the incoming text contains the matching text (case-insensitive). Connect the TRUE output when it matches and the FALSE output otherwise.
                  </p>
                </div>
              )}

              <div>
                <p className="mb-2 text-[11px] font-medium text-slate-400">
                  Node identifier
                </p>
                <p className="break-all rounded-lg border border-white/5 bg-white/[0.025] p-3 font-mono text-[10px] text-slate-500">
                  {selectedNodeData.id}
                </p>
              </div>

              <button
                onClick={deleteSelectedNode}
                className="w-full rounded-lg border border-red-400/20 bg-red-400/[0.04] px-3 py-2.5 text-xs font-medium text-red-300 transition hover:bg-red-400/10"
              >
                Delete selected node
              </button>
            </div>
          ) : (
            <div className="flex flex-1 flex-col items-center justify-center text-center">
              <div className="mb-3 text-3xl text-slate-700">
                o
              </div>
              <p className="text-xs font-medium text-slate-400">
                No node selected
              </p>
              <p className="mt-2 text-[10px] leading-5 text-slate-600">
                Select a node on the canvas to edit its configuration.
              </p>
            </div>
          )}
        </aside>
      </div>

      {/* EXECUTION RESULTS */}
      <section className="max-h-56 shrink-0 overflow-y-auto border-t border-white/10 bg-[#0b0f18]">
        <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 md:px-6">
          <div>
            <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
              Execution results
            </h2>
            <p className="mt-1 text-[10px] text-slate-500">
              {execution
                ? `Execution ID: ${execution.execution_id}`
                : "Run your workflow to inspect node results."}
            </p>
          </div>

          <button
            onClick={() => loadRunHistory()}
            disabled={!workflowId || isLoadingHistory}
            className="rounded-lg border border-white/10 px-3 py-2 text-[10px] text-slate-400 transition hover:border-cyan-400/30 hover:text-cyan-300 disabled:opacity-40"
          >
            {isLoadingHistory ? "Loading history..." : "Refresh history"}
          </button>
        </div>

        {execution && (
          <div className="space-y-3 px-4 pb-4 md:px-6">
            <div className="flex flex-wrap items-center gap-4 text-[10px]">
              <span>
                Status:{" "}
                <span
                  className={
                    execution.status === "completed"
                      ? "font-semibold text-emerald-400"
                      : "font-semibold text-red-400"
                  }
                >
                  {execution.status.toUpperCase()}
                </span>
              </span>

              <span className="text-slate-500">
                Duration: {execution.duration_seconds}s
              </span>

              <span className="text-slate-500">
                Nodes: {execution.node_results.length}
              </span>
            </div>

            {execution.node_results.map((result) => (
              <div
                key={result.node_id}
                className="rounded-lg border border-white/5 bg-white/[0.025] p-3"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-xs font-medium text-slate-200">
                    {result.node_type.toUpperCase()} - {result.node_id}
                  </span>
                  <span
                    className={`text-[10px] font-semibold ${
                      result.status === "completed"
                        ? "text-emerald-400"
                        : "text-red-400"
                    }`}
                  >
                    {result.status.toUpperCase()}
                  </span>
                </div>

                <p className="mt-1 text-[10px] text-slate-500">
                  Duration: {result.duration_seconds}s
                </p>
                {result.selected_branch && (
                  <p className={`mt-2 text-[10px] font-semibold ${
                    result.selected_branch === "true"
                      ? "text-emerald-400"
                      : "text-rose-400"
                  }`}>
                    Selected branch: {result.selected_branch.toUpperCase()}
                  </p>
                )}

                {result.skip_reason && (
                  <p className="mt-2 text-[10px] text-amber-400">
                    Skipped: {result.skip_reason}
                  </p>
                )}

                {result.error && (
                  <p className="mt-2 whitespace-pre-wrap text-[10px] text-red-300">
                    {result.error}
                  </p>
                )}
              </div>
            ))}

            {execution.error && (
              <p className="text-xs text-red-300">
                {execution.error}
              </p>
            )}

            {execution.output && (
              <div>
                <p className="mb-2 text-[10px] font-semibold uppercase tracking-wider text-cyan-300">
                  Final output
                </p>
                <pre className="max-h-40 overflow-auto whitespace-pre-wrap rounded-lg border border-cyan-400/10 bg-[#080b12] p-3 text-xs leading-5 text-slate-300">
                  {execution.output}
                </pre>
              </div>
            )}
          </div>
        )}

        {runHistory.length > 0 && (
          <div className="border-t border-white/5 px-4 py-3 md:px-6">
            <p className="mb-2 text-[10px] font-semibold uppercase tracking-wider text-slate-500">
              Previous executions ({runHistory.length})
            </p>

            <div className="flex flex-wrap gap-2">
              {runHistory.map((run) => (
                <button
                  key={run.execution_id}
                  onClick={() => showPreviousRun(run)}
                  className="rounded-lg border border-white/10 bg-white/[0.025] px-3 py-2 text-left transition hover:border-cyan-400/30"
                >
                  <span
                    className={`block text-[10px] font-semibold ${
                      run.status === "completed"
                        ? "text-emerald-400"
                        : "text-red-400"
                    }`}
                  >
                    {run.status.toUpperCase()}
                  </span>
                  <span className="mt-1 block text-[9px] text-slate-500">
                    {new Date(run.started_at).toLocaleString()}
                  </span>
                </button>
              ))}
            </div>
          </div>
        )}
      </section>

      {/* BOTTOM STATUS BAR */}
      <footer className="flex min-h-9 items-center justify-between border-t border-white/10 bg-[#0b0f18] px-4 text-[10px] text-slate-500">
        <div className="flex items-center gap-4">
          <span className="flex items-center gap-2">
            <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
            {isRunning ? "Executing workflow" : "Editor ready"}
          </span>
          <span className="hidden sm:inline">
            Visual workflow designer
          </span>
        </div>

        <span>DEVFORGE AI - WORKFLOW ENGINE</span>
      </footer>
    </main>
  );
}

export default function WorkflowBuilderPage() {
  return (
    <ReactFlowProvider>
      <WorkflowEditor />
    </ReactFlowProvider>
  );
}
