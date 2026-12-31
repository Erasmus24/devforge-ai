
"use client";

import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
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

type OnboardingTask = {
  task_id: string;
  title: string;
  owner: string;
  due_date: string;
  required: boolean;
};

type WorkflowNodeData = {
  label: string;
  description: string;
  category: string;
  icon: string;
  color: string;
  prompt?: string;
  job_requirements?: string[];
  evaluation_criteria?: string[];
  onboarding_tasks?: OnboardingTask[];
  condition_value?: string;
  categories?: Record<string, string[]>;
  categories_json?: string;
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
type WorkflowGenerationProposal = {
  name: string;
  nodes: WorkflowNode[];
  edges: Edge[];
};

function getWorkflowContentSnapshot(
  name: string,
  nodes: WorkflowNode[],
  edges: Edge[]
): string {
  return JSON.stringify({
    name,
    nodes: nodes.map(({ id, type, position, data }) => ({
      id,
      type,
      position,
      data,
    })),
    edges: edges.map(
      ({ id, source, target, sourceHandle, targetHandle }) => ({
        id,
        source,
        target,
        sourceHandle,
        targetHandle,
      })
    ),
  });
}

type NodeExecutionResult = {
  node_id: string;
  node_type: string;
  status: string;
  output: string;
  output_data?: unknown;
  has_output_data?: boolean;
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
  output_data?: unknown;
  has_output_data?: boolean;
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
  input_data?: unknown;
  has_input_data?: boolean;
  output_data?: unknown;
  has_output_data?: boolean;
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
    type: "ticket_classification",
    label: "Ticket Classification",
    description: "Classify support tickets and assess priority",
    icon: "TICKET",
    color: "#2dd4bf",
  },
  {
    type: "sentiment_analysis",
    label: "Sentiment Analysis",
    description: "Detect customer sentiment and assess emotional intensity",
    icon: "SENTIMENT",
    color: "#a78bfa",
  },
  {
    type: "escalation_assessment",
    label: "Escalation Assessment",
    description: "Combine ticket classification and sentiment to determine escalation",
    icon: "ESCALATE",
    color: "#f59e0b",
  },
  {
    type: "invoice_extraction",
    label: "Invoice Extraction",
    description: "Extract structured invoice details from supplied text",
    icon: "INVOICE",
    color: "#2dd4bf",
  },
  {
    type: "invoice_validation",
    label: "Invoice Validation",
    description: "Validate invoice fields and financial calculations",
    icon: "VALIDATE",
    color: "#34d399",
  },
  {
    type: "transaction_categorization",
    label: "Transaction Categorisation",
    description: "Categorise bank transactions and flag uncertain matches for review",
    icon: "CATEGORIZE",
    color: "#38bdf8",
  },
  {
    type: "expense_management",
    label: "Expense Management",
    description: "Validate expenses, flag duplicates and missing receipts for human review, and calculate totals by currency",
    icon: "EXPENSE",
    color: "#34d399",
  },
  {
    type: "bank_reconciliation",
    label: "Bank Reconciliation",
    description: "Compare bank statement transactions with ledger records, identify matches and discrepancies, and flag unmatched or ambiguous records for human review",
    icon: "RECONCILE",
    color: "#38bdf8",
  },
  {
    type: "financial_reporting",
    label: "Financial Reporting",
    description: "Generate read-only income, expenditure, net, and category summaries by currency for a reporting period",
    icon: "REPORT",
    color: "#34d399",
  },  {
    type: "payment_approval",
    label: "Payment Approval",
    description: "Create a pending payment approval request for an explicit human decision; never execute payments",
    icon: "APPROVAL",
    color: "#f59e0b",
  },
  {
    type: "resume_parsing",
    label: "Resume Parsing",
    description: "Extract factual candidate profile details from supplied resume content",
    icon: "RESUME",
    color: "#38bdf8",
  },
  {
    type: "candidate_screening",
    label: "Candidate Screening",
    description: "Assess candidate evidence against explicit job requirements with human review",
    icon: "SCREEN",
    color: "#818cf8",
  },
  {
    type: "interview_evaluation",
    label: "Interview Evaluation",
    description: "Evaluate interview evidence against explicit criteria with human review",
    icon: "INTERVIEW",
    color: "#a78bfa",
  },
  {
    type: "employee_onboarding",
    label: "Employee Onboarding",
    description: "Plan and track employee onboarding tasks, owners, due dates, and completion",
    icon: "ONBOARD",
    color: "#34d399",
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

  const [workflowDataInput, setWorkflowDataInput] =
    useState("");

  const [execution, setExecution] =
    useState<WorkflowExecution | null>(null);
  const executionResultsRef = useRef<HTMLElement | null>(null);

  const [runHistory, setRunHistory] =
    useState<WorkflowRun[]>([]);

  const [notification, setNotification] =
    useState("");

  const [isSaving, setIsSaving] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [isRunning, setIsRunning] = useState(false);
  const [isLoadingHistory, setIsLoadingHistory] =
    useState(false);


  const [generationDescription, setGenerationDescription] =
    useState("");

  const [isGenerating, setIsGenerating] = useState(false);

  const [generationError, setGenerationError] = useState("");

  const canvasBaselineRef = useRef(
    getWorkflowContentSnapshot(
      "My AI Workflow",
      initialNodes,
      initialEdges
    )
  );const [isInputExpanded, setIsInputExpanded] = useState(false);
  const [isNodeLibraryOpen, setIsNodeLibraryOpen] = useState(false);
  const [isConfigurationOpen, setIsConfigurationOpen] = useState(false);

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
        job_requirements: [],
        evaluation_criteria: [],
        onboarding_tasks: [],
        condition_value: "",
        categories_json: "",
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
    value: string | string[] | OnboardingTask[]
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
      const nodesForSave = nodes.map((node) => {
        const { categories_json, ...nodeData } = node.data;

        if (nodeData.category === "transaction_categorization") {
          const rulesText =
            categories_json ??
            (nodeData.categories
              ? JSON.stringify(nodeData.categories)
              : "");

          if (rulesText.trim()) {
            let parsedRules: unknown;

            try {
              parsedRules = JSON.parse(rulesText);
            } catch {
              throw new Error(
                "Transaction categorisation rules must contain valid JSON."
              );
            }

            if (
              !parsedRules ||
              typeof parsedRules !== "object" ||
              Array.isArray(parsedRules)
            ) {
              throw new Error(
                "Transaction categorisation rules must be a JSON object."
              );
            }

            const rules = parsedRules as Record<string, unknown>;

            if (
              Object.keys(rules).length === 0 ||
              Object.entries(rules).some(
                ([name, keywords]) =>
                  !name.trim() ||
                  !Array.isArray(keywords) ||
                  keywords.length === 0 ||
                  keywords.some(
                    (keyword) =>
                      typeof keyword !== "string" || !keyword.trim()
                  )
              )
            ) {
              throw new Error(
                "Each category must have a name and at least one non-empty keyword."
              );
            }

            return {
              ...node,
              data: {
                ...nodeData,
                categories: rules as Record<string, string[]>,
              },
            };
          }

          const { categories, ...nodeDataWithoutRules } = nodeData;

          return {
            ...node,
            data: nodeDataWithoutRules,
          };
        }

        return {
          ...node,
          data: nodeData,
        };
      });

      const payload = {
        name: workflowName.trim(),
        nodes: nodesForSave,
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

      canvasBaselineRef.current = getWorkflowContentSnapshot(
        saved.name,
        saved.nodes,
        saved.edges
      );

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

      canvasBaselineRef.current = getWorkflowContentSnapshot(
        saved.name,
        saved.nodes,
        saved.edges
      );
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

    const hasTextInput = workflowInput.trim().length > 0;
    const hasStructuredInput = workflowDataInput.trim().length > 0;

    if (!hasTextInput && !hasStructuredInput) {
      notify("Enter text input or structured JSON data first.");
      return;
    }

    let structuredData: unknown;

    if (hasStructuredInput) {
      try {
        structuredData = JSON.parse(workflowDataInput);
      } catch {
        notify("Structured input must contain valid JSON.");
        return;
      }
    }

    const requestBody: {
      input?: string;
      data?: unknown;
    } = {};

    if (hasTextInput) {
      requestBody.input = workflowInput;
    }

    if (hasStructuredInput) {
      requestBody.data = structuredData;
    }

    setIsRunning(true);
    setExecution(null);

    try {
      const result = await apiRequest<WorkflowExecution>(
        `/api/ai/workflows/${workflowId}/execute`,
        {
          method: "POST",
          body: JSON.stringify(requestBody),
        }
      );

      setExecution(result);

      window.setTimeout(() => {
        executionResultsRef.current?.scrollIntoView({
          behavior: "smooth",
          block: "start",
        });
      }, 150);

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
      output_data: run.output_data,
      has_output_data: run.has_output_data,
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

  async function generateWorkflow() {
    const description = generationDescription.trim();

    if (description.length < 10) {
      setGenerationError(
        "Please describe the workflow in at least 10 characters."
      );
      return;
    }

    const currentSnapshot = getWorkflowContentSnapshot(
      workflowName,
      nodes,
      edges
    );

    if (
      currentSnapshot !== canvasBaselineRef.current &&
      !window.confirm(
        "Generating a new workflow will replace your current canvas, including unsaved changes. Continue?"
      )
    ) {
      return;
    }

    setIsGenerating(true);
    setGenerationError("");

    try {
      const proposal = await apiRequest<WorkflowGenerationProposal>(
        "/api/ai/workflows/generate",
        {
          method: "POST",
          body: JSON.stringify({ description }),
        }
      );

      setNodes(proposal.nodes);
      setEdges(proposal.edges);
      setWorkflowName(proposal.name);
      setWorkflowId(null);
      setSelectedSavedWorkflow("");
      setSelectedNode(null);
      setExecution(null);
      setRunHistory([]);

      notify(
        "AI workflow generated. Review the canvas and save when ready."
      );

      window.setTimeout(() => {
        fitView({ padding: 0.2 });
      }, 100);
    } catch (error) {
      setGenerationError(
        error instanceof Error
          ? error.message
          : "Workflow generation failed. Please try again."
      );
    } finally {
      setIsGenerating(false);
    }
  }

  function clearWorkflow() {
    setNodes([]);
    setEdges([]);
    setSelectedNode(null);
    setWorkflowId(null);
    setExecution(null);
    setRunHistory([]);
    setWorkflowName("My AI Workflow");

    canvasBaselineRef.current = getWorkflowContentSnapshot(
      "My AI Workflow",
      [],
      []
    );
    notify("Canvas cleared. Save it as a new workflow when ready.");
  }

  return (
    <main className="flex min-h-screen flex-col bg-[#080b12] text-slate-100">
      {/* TOP TOOLBAR */}
      <header className="z-10 flex min-h-20 flex-wrap items-center justify-between gap-4 border-b border-white/10 bg-[#0b0f18] px-5 py-4 md:px-8">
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
      <div className="flex flex-wrap items-center gap-4 border-b border-white/10 bg-[#0b0f18] px-5 py-4 md:px-8">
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
      <section className="shrink-0 border-b border-white/10 bg-[#0b0f18] px-5 py-3 md:px-8">
        <button
          type="button"
          onClick={() => setIsInputExpanded(!isInputExpanded)}
          aria-expanded={isInputExpanded}
          className="flex w-full items-center justify-between text-left"
        >
          <span className="text-xs font-semibold uppercase tracking-wider text-slate-300">
            Workflow input &amp; structured JSON
          </span>
          <span className="text-xs text-cyan-300">
            {isInputExpanded ? "Hide inputs" : "Show inputs"}
          </span>
        </button>

        {isInputExpanded && (
          <div className="mt-4 flex flex-wrap items-end gap-5">
            <div className="min-w-[280px] flex-1">
              <label
                htmlFor="workflow-input"
                className="mb-2 block text-[10px] font-semibold uppercase tracking-wider text-slate-400"
              >
                Workflow input
              </label>
              <textarea
                id="workflow-input"
                rows={3}
                value={workflowInput}
                onChange={(event) => setWorkflowInput(event.target.value)}
                placeholder="Describe what you want the workflow to do..."
                className="w-full resize-y rounded-lg border border-white/10 bg-[#080b12] px-3 py-2 text-xs leading-5 text-slate-300 outline-none focus:border-cyan-400/40"
              />
            </div>

            <div className="min-w-[280px] flex-1">
              <label
                htmlFor="workflow-data-input"
                className="mb-2 block text-[10px] font-semibold uppercase tracking-wider text-slate-400"
              >
                Structured JSON data (optional)
              </label>
              <textarea
                id="workflow-data-input"
                rows={4}
                value={workflowDataInput}
                onChange={(event) => setWorkflowDataInput(event.target.value)}
                placeholder={'Example: {"customer": {"name": "Alex"}, "orders": [1, 2, 3]}'}
                spellCheck={false}
                className="w-full resize-y rounded-lg border border-white/10 bg-[#080b12] px-3 py-2 font-mono text-xs leading-5 text-cyan-200 outline-none focus:border-cyan-400/40"
              />
              <p className="mt-1 text-[10px] text-slate-500">
                Provide an object, array, string, number, boolean or null.
              </p>
            </div>

            <div className="pb-1 text-[10px] text-slate-500">
              Backend: <span className="text-emerald-400">{API_URL}</span>
            </div>
          </div>
        )}
      </section>
      {/* AI WORKFLOW GENERATOR */}
      <section className="shrink-0 border-b border-cyan-400/15 bg-[#0d1420] px-5 py-5 md:px-8">
        <div className="mx-auto max-w-5xl">
          <div className="mb-3">
            <h2 className="text-sm font-semibold text-cyan-300">
              Generate workflow with AI
            </h2>
            <p className="mt-1 text-xs leading-5 text-slate-400">
              Describe the automation you want to build. Gemini will create a draft on the canvas for you to review.
            </p>
          </div>

          <textarea
            value={generationDescription}
            onChange={(event) => {
              setGenerationDescription(event.target.value);
              if (generationError) setGenerationError("");
            }}
            rows={3}
            maxLength={4000}
            disabled={isGenerating}
            aria-label="Describe the workflow to generate"
            placeholder="Example: When a new support request arrives, analyse it with AI, classify its urgency, route urgent requests for review, and return a response."
            className="w-full resize-y rounded-lg border border-white/10 bg-[#080b12] px-3 py-3 text-xs leading-5 text-slate-200 outline-none placeholder:text-slate-600 focus:border-cyan-400/40 disabled:opacity-60"
          />

          <div className="mt-3 flex flex-wrap items-center justify-between gap-3">
            <p className="text-[10px] leading-4 text-slate-500">
              AI creates a proposal only. Review and save it yourself; it will not run automatically.
            </p>

            <button
              type="button"
              onClick={generateWorkflow}
              disabled={isGenerating || generationDescription.trim().length < 10}
              className="rounded-lg bg-cyan-400 px-4 py-2.5 text-xs font-semibold text-slate-950 transition hover:bg-cyan-300 disabled:cursor-not-allowed disabled:opacity-40"
            >
              {isGenerating ? "Generating..." : "Generate workflow"}
            </button>
          </div>

          {isGenerating && (
            <p className="mt-3 text-xs text-cyan-300" role="status">
              Gemini is designing your workflow...
            </p>
          )}

          {generationError && (
            <p className="mt-3 text-xs text-red-400" role="alert">
              {generationError}
            </p>
          )}
        </div>
      </section>

      {/* MAIN EDITOR */}
      <div className="relative flex min-h-[680px] flex-1">
        {/* NODE LIBRARY */}
        <aside className={`absolute inset-y-0 left-0 z-30 flex w-72 flex-col border-r border-white/10 bg-[#0b0f18] p-5 shadow-2xl transition-transform duration-300 ${isNodeLibraryOpen ? "translate-x-0" : "-translate-x-full"}`}>
          <div className="mb-6">
            <h2 className="text-xs font-semibold uppercase tracking-[0.18em] text-slate-300">
              Node library
            </h2>
            <p className="mt-2 text-[11px] leading-5 text-slate-500">
              Drag components onto the canvas to build your workflow.
            </p>
          </div>

          <div className="space-y-3 overflow-y-auto">
            {nodeLibrary.map((item) => (
              <div
                key={item.type}
                draggable
                onDragStart={(event) =>
                  handleDragStart(event, item.type)
                }
                className="group flex cursor-grab items-center gap-4 rounded-xl border border-white/5 bg-white/[0.025] p-4 transition hover:border-cyan-400/30 hover:bg-cyan-400/[0.05] active:cursor-grabbing"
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
          <div className="absolute left-1/2 top-5 z-40 flex -translate-x-1/2 flex-wrap justify-center gap-2">
            <button
              type="button"
              onClick={() => setIsNodeLibraryOpen(!isNodeLibraryOpen)}
              aria-expanded={isNodeLibraryOpen}
              className="rounded-lg border border-white/10 bg-[#111827] px-3 py-2 text-xs font-medium text-slate-300 shadow-lg transition hover:border-cyan-400/40 hover:text-cyan-300"
            >
              {isNodeLibraryOpen ? "Hide node library" : "Node library"}
            </button>
            <button
              type="button"
              onClick={() => setIsConfigurationOpen(!isConfigurationOpen)}
              aria-expanded={isConfigurationOpen}
              className="rounded-lg border border-white/10 bg-[#111827] px-3 py-2 text-xs font-medium text-slate-300 shadow-lg transition hover:border-cyan-400/40 hover:text-cyan-300"
            >
              {isConfigurationOpen ? "Hide configuration" : "Configuration"}
            </button>
          </div>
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
        <aside className={`absolute inset-y-0 right-0 z-30 flex w-80 max-w-[90%] flex-col overflow-y-auto border-l border-white/10 bg-[#0b0f18] p-5 shadow-2xl transition-transform duration-300 ${isConfigurationOpen ? "translate-x-0" : "translate-x-full"}`}>
          <div className="mb-6">
            <h2 className="text-xs font-semibold uppercase tracking-[0.18em] text-slate-300">
              Configuration
            </h2>
            <p className="mt-2 text-[11px] text-slate-500">
              Configure the selected workflow component.
            </p>
          </div>

          {selectedNodeData ? (
            <div className="space-y-6">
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
                  rows={4}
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

              {selectedNodeData.data.category === "employee_onboarding" && (
                <div className="space-y-4">
                  <div>
                    <div className="flex items-center justify-between gap-2">
                      <label className="text-[11px] font-medium text-slate-400">
                        Onboarding tasks
                      </label>
                      <button
                        type="button"
                        disabled={(selectedNodeData.data.onboarding_tasks || []).length >= 100}
                        onClick={() => {
                          const tasks = selectedNodeData.data.onboarding_tasks || [];
                          updateSelectedNode("onboarding_tasks", [
                            ...tasks,
                            {
                              task_id: `task-${Date.now()}`,
                              title: "",
                              owner: "",
                              due_date: "",
                              required: true,
                            },
                          ]);
                        }}
                        className="rounded-lg border border-emerald-400/20 px-2 py-1 text-[10px] font-medium text-emerald-300 transition hover:bg-emerald-400/10 disabled:cursor-not-allowed disabled:opacity-40"
                      >
                        + Add task
                      </button>
                    </div>
                    <p className="mt-1 text-[10px] leading-4 text-slate-500">
                      Define administrative onboarding tasks, owners and due dates.
                      Maximum 100 tasks.
                    </p>
                  </div>

                  {(selectedNodeData.data.onboarding_tasks || []).length === 0 && (
                    <p className="rounded-lg border border-dashed border-white/10 p-4 text-center text-[11px] text-slate-500">
                      No onboarding tasks added yet.
                    </p>
                  )}

                  {(selectedNodeData.data.onboarding_tasks || []).map((task, index) => (
                    <div
                      key={task.task_id}
                      className="space-y-3 rounded-xl border border-white/10 bg-white/[0.02] p-3"
                    >
                      <div className="flex items-center justify-between">
                        <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                          Task {index + 1}
                        </span>
                        <button
                          type="button"
                          onClick={() => {
                            const tasks = selectedNodeData.data.onboarding_tasks || [];
                            updateSelectedNode(
                              "onboarding_tasks",
                              tasks.filter((item) => item.task_id !== task.task_id)
                            );
                          }}
                          className="text-[10px] text-rose-400 transition hover:text-rose-300"
                        >
                          Remove
                        </button>
                      </div>

                      <div>
                        <label className="mb-1 block text-[10px] text-slate-400">
                          Task ID
                        </label>
                        <input
                          value={task.task_id}
                          onChange={(event) => {
                            const tasks = selectedNodeData.data.onboarding_tasks || [];
                            updateSelectedNode(
                              "onboarding_tasks",
                              tasks.map((item) =>
                                item.task_id === task.task_id
                                  ? { ...item, task_id: event.target.value }
                                  : item
                              )
                            );
                          }}
                          className="w-full rounded-lg border border-white/10 bg-[#080b12] px-3 py-2 text-xs text-slate-200 outline-none focus:border-cyan-400/40"
                        />
                      </div>

                      <div>
                        <label className="mb-1 block text-[10px] text-slate-400">
                          Task title
                        </label>
                        <input
                          value={task.title}
                          onChange={(event) => {
                            const tasks = selectedNodeData.data.onboarding_tasks || [];
                            updateSelectedNode(
                              "onboarding_tasks",
                              tasks.map((item) =>
                                item.task_id === task.task_id
                                  ? { ...item, title: event.target.value }
                                  : item
                              )
                            );
                          }}
                          placeholder="e.g. Prepare employee workstation"
                          className="w-full rounded-lg border border-white/10 bg-[#080b12] px-3 py-2 text-xs text-slate-200 outline-none focus:border-cyan-400/40"
                        />
                      </div>

                      <div>
                        <label className="mb-1 block text-[10px] text-slate-400">
                          Owner
                        </label>
                        <input
                          value={task.owner}
                          onChange={(event) => {
                            const tasks = selectedNodeData.data.onboarding_tasks || [];
                            updateSelectedNode(
                              "onboarding_tasks",
                              tasks.map((item) =>
                                item.task_id === task.task_id
                                  ? { ...item, owner: event.target.value }
                                  : item
                              )
                            );
                          }}
                          placeholder="e.g. IT Department"
                          className="w-full rounded-lg border border-white/10 bg-[#080b12] px-3 py-2 text-xs text-slate-200 outline-none focus:border-cyan-400/40"
                        />
                      </div>

                      <div>
                        <label className="mb-1 block text-[10px] text-slate-400">
                          Due date
                        </label>
                        <input
                          type="date"
                          value={task.due_date}
                          onChange={(event) => {
                            const tasks = selectedNodeData.data.onboarding_tasks || [];
                            updateSelectedNode(
                              "onboarding_tasks",
                              tasks.map((item) =>
                                item.task_id === task.task_id
                                  ? { ...item, due_date: event.target.value }
                                  : item
                              )
                            );
                          }}
                          className="w-full rounded-lg border border-white/10 bg-[#080b12] px-3 py-2 text-xs text-slate-200 outline-none focus:border-cyan-400/40"
                        />
                      </div>

                      <label className="flex items-center gap-2 text-[11px] text-slate-400">
                        <input
                          type="checkbox"
                          checked={task.required}
                          onChange={(event) => {
                            const tasks = selectedNodeData.data.onboarding_tasks || [];
                            updateSelectedNode(
                              "onboarding_tasks",
                              tasks.map((item) =>
                                item.task_id === task.task_id
                                  ? { ...item, required: event.target.checked }
                                  : item
                              )
                            );
                          }}
                          className="accent-emerald-400"
                        />
                        Required onboarding task
                      </label>
                    </div>
                  ))}

                  <p className="text-[10px] leading-4 text-slate-500">
                    Connect this node to an upstream node that supplies structured
                    employee data. Completion tracking is supplied through the
                    workflow input.
                  </p>
                </div>
              )}

              {selectedNodeData.data.category === "interview_evaluation" && (
                <div>
                  <label className="mb-2 block text-[11px] font-medium text-slate-400">
                    Interview evaluation criteria
                  </label>
                  <textarea
                    rows={7}
                    value={(selectedNodeData.data.evaluation_criteria || []).join("\n")}
                    onChange={(event) =>
                      updateSelectedNode(
                        "evaluation_criteria",
                        event.target.value
                          .split("\n")
                          .map((criterion) => criterion.trim().slice(0, 500))
                          .filter(Boolean)
                          .slice(0, 50)
                      )
                    }
                    placeholder={"Enter one job-related evaluation criterion per line...\nExample: Explains technical decisions clearly"}
                    className="w-full resize-y rounded-lg border border-white/10 bg-[#080b12] px-3 py-2 text-xs leading-5 text-slate-300 outline-none focus:border-cyan-400/40"
                  />
                  <p className="mt-2 text-[10px] leading-4 text-slate-500">
                    Add up to 50 criteria, each no longer than 500 characters.
                    Assess only job-related interview evidence. Every evaluation requires human review.
                    No automated scores, rankings, hiring or rejection decisions are produced.
                  </p>
                </div>
              )}

              {selectedNodeData.data.category === "candidate_screening" && (
                <div>
                  <label className="mb-2 block text-[11px] font-medium text-slate-400">
                    Job requirements
                  </label>
                  <textarea
                    rows={7}
                    value={(selectedNodeData.data.job_requirements || []).join("\n")}
                    onChange={(event) =>
                      updateSelectedNode(
                        "job_requirements",
                        event.target.value
                          .split("\n")
                          .map((requirement) => requirement.trim())
                          .filter(Boolean)
                      )
                    }
                    placeholder={"Enter one job-related requirement per line...\nExample: 3+ years of React experience"}
                    className="w-full resize-y rounded-lg border border-white/10 bg-[#080b12] px-3 py-2 text-xs leading-5 text-slate-300 outline-none focus:border-cyan-400/40"
                  />
                  <p className="mt-2 text-[10px] leading-4 text-slate-500">
                    Add up to 50 requirements, each no longer than 500 characters.
                    Screening assesses job-related evidence only and always requires human review.
                    It does not rank or automatically reject candidates.
                  </p>
                </div>
              )}
              {selectedNodeData.data.category === "transaction_categorization" && (
                <div>
                  <label className="mb-2 block text-[11px] font-medium text-slate-400">
                    Transaction category rules (JSON)
                  </label>
                  <textarea
                    rows={10}
                    spellCheck={false}
                    value={
                      selectedNodeData.data.categories_json ??
                      (selectedNodeData.data.categories
                        ? JSON.stringify(selectedNodeData.data.categories, null, 2)
                        : "")
                    }
                    onChange={(event) =>
                      updateSelectedNode("categories_json", event.target.value)
                    }
                    placeholder={'{\n  "groceries": ["checkers", "pick n pay"],\n  "transport": ["fuel", "petrol"],\n  "income": ["salary", "payroll"]\n}'}
                    className="w-full resize-y rounded-lg border border-white/10 bg-[#080b12] px-3 py-2 font-mono text-xs leading-5 text-slate-300 outline-none focus:border-cyan-400/40"
                  />
                  <p className="mt-2 text-[10px] leading-4 text-slate-500">
                    Define category names and matching keywords. Leave blank to use
                    the built-in Finance categories. Transactions arrive through
                    structured workflow input. Ambiguous or unmatched transactions
                    are flagged for human review.
                  </p>
                </div>
              )}

              {[
                "gemini",
                "coding",
                "debugging",
                "testing",
                "review",
                "ticket_classification",
                "sentiment_analysis",
                "invoice_extraction",
                "resume_parsing",
                "candidate_screening",
                "interview_evaluation",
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
                <p className="break-all rounded-xl border border-white/5 bg-white/[0.025] p-4 font-mono text-[10px] text-slate-500">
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
      <section ref={executionResultsRef} className="shrink-0 scroll-mt-4 border-t border-white/10 bg-[#0b0f18]">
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
          <div className="space-y-4 px-5 pb-5 md:px-8">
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
                className="rounded-xl border border-white/5 bg-white/[0.025] p-4"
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

            {execution.has_output_data && (
              <div>
                <p className="mb-2 text-[10px] font-semibold uppercase tracking-wider text-cyan-300">
                  Structured output
                </p>
                <pre className="max-h-40 overflow-auto whitespace-pre-wrap rounded-lg border border-cyan-400/10 bg-[#080b12] p-3 font-mono text-xs leading-5 text-cyan-200">
                  {JSON.stringify(execution.output_data, null, 2)}
                </pre>
              </div>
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
