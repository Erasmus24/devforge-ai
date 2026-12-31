from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping


@dataclass(frozen=True)
class NodeDefinition:
    category: str
    domain: str
    label: str
    description: str
    icon: str
    color: str
    handler: str
    input_type: str = "text"
    output_type: str = "text"
    required_config_fields: tuple[str, ...] = ()
    optional_config_fields: tuple[str, ...] = ()
    accepts_structured_input: bool = False
    produces_structured_output: bool = False


_DEFINITIONS = {
    "trigger": NodeDefinition(
        category="trigger",
        domain="core",
        label="Start",
        description="Start a workflow",
        icon="START",
        color="#22d3ee",
        handler="passthrough",
        accepts_structured_input=True,
        produces_structured_output=True,
    ),
    "gemini": NodeDefinition(
        category="gemini",
        domain="general",
        label="Gemini AI",
        description="Generate AI responses",
        icon="AI",
        color="#60a5fa",
        handler="llm",
        optional_config_fields=("prompt",),
    ),
    "coding": NodeDefinition(
        category="coding",
        domain="software_engineering",
        label="Coding Agent",
        description="Generate and improve code",
        icon="</>",
        color="#22d3ee",
        handler="coding_agent",
        optional_config_fields=("prompt",),
    ),
    "debugging": NodeDefinition(
        category="debugging",
        domain="software_engineering",
        label="Debugging Agent",
        description="Find and fix bugs",
        icon="BUG",
        color="#f59e0b",
        handler="debugging_agent",
        optional_config_fields=("prompt",),
    ),
    "testing": NodeDefinition(
        category="testing",
        domain="software_engineering",
        label="Testing Agent",
        description="Generate software tests",
        icon="TEST",
        color="#a78bfa",
        handler="testing_agent",
        optional_config_fields=("prompt",),
    ),
    "review": NodeDefinition(
        category="review",
        domain="software_engineering",
        label="Code Review",
        description="Review code quality",
        icon="REVIEW",
        color="#f472b6",
        handler="code_review_agent",
        optional_config_fields=("prompt",),
    ),
    "ticket_classification": NodeDefinition(
        category="ticket_classification",
        domain="customer_support",
        label="Ticket Classification",
        description="Classify support tickets and assess priority",
        icon="TICKET",
        color="#2dd4bf",
        handler="ticket_classifier",
        optional_config_fields=("prompt",),
        accepts_structured_input=True,
        produces_structured_output=True,
    ),
    "sentiment_analysis": NodeDefinition(
        category="sentiment_analysis",
        domain="customer_support",
        label="Sentiment Analysis",
        description="Detect customer sentiment and assess emotional intensity",
        icon="SENTIMENT",
        color="#a78bfa",
        handler="sentiment_analyzer",
        optional_config_fields=("prompt",),
        accepts_structured_input=True,
        produces_structured_output=True,
    ),
    "escalation_assessment": NodeDefinition(
        category="escalation_assessment",
        domain="customer_support",
        label="Escalation Assessment",
        description="Assess support escalation using ticket classification and customer sentiment",
        icon="ESCALATE",
        color="#f59e0b",
        handler="escalation_assessor",
        accepts_structured_input=True,
        produces_structured_output=True,
    ),
    "invoice_extraction": NodeDefinition(
        category="invoice_extraction",
        domain="finance",
        label="Invoice Extraction",
        description="Extract structured invoice details from supplied text",
        icon="INVOICE",
        color="#2dd4bf",
        handler="invoice_extractor",
        optional_config_fields=("prompt",),
        accepts_structured_input=True,
        produces_structured_output=True,
    ),
    "invoice_validation": NodeDefinition(
        category="invoice_validation",
        domain="finance",
        label="Invoice Validation",
        description="Validate invoice fields and financial calculations",
        icon="VALIDATE",
        color="#34d399",
        handler="invoice_validator",
        accepts_structured_input=True,
        produces_structured_output=True,
    ),
    "expense_management": NodeDefinition(
        category="expense_management",
        domain="finance",
        label="Expense Management",
        description="Validate submitted expenses, flag duplicates and missing receipts for human review, and calculate totals by currency",
        icon="EXPENSE",
        color="#34d399",
        handler="expense_manager",
        accepts_structured_input=True,
        produces_structured_output=True,
    ),
    "bank_reconciliation": NodeDefinition(
        category="bank_reconciliation",
        domain="finance",
        label="Bank Reconciliation",
        description="Compare bank statement transactions with ledger records, identify matches and discrepancies, and flag unmatched or ambiguous records for human review",
        icon="RECONCILE",
        color="#38bdf8",
        handler="bank_reconciler",
        accepts_structured_input=True,
        produces_structured_output=True,
    ),
    "transaction_categorization": NodeDefinition(
        category="transaction_categorization",
        domain="finance",
        label="Transaction Categorisation",
        description="Categorise bank transactions using configurable rules and flag uncertain matches for human review",
        icon="CATEGORIZE",
        color="#38bdf8",
        handler="transaction_categorizer",
        optional_config_fields=("categories",),
        accepts_structured_input=True,
        produces_structured_output=True,
    ),
    "payment_approval": NodeDefinition(
        category="payment_approval",
        domain="finance",
        label="Payment Approval",
        description="Create a pending payment approval request for an explicit human decision; never execute payments",
        icon="APPROVAL",
        color="#f59e0b",
        handler="payment_approval",
        accepts_structured_input=True,
        produces_structured_output=True,
    ),    "financial_reporting": NodeDefinition(
        category="financial_reporting",
        domain="finance",
        label="Financial Reporting",
        description="Generate read-only income, expenditure, net, and category summaries by currency for a reporting period",
        icon="REPORT",
        color="#34d399",
        handler="financial_reporting",
        accepts_structured_input=True,
        produces_structured_output=True,
    ),
    "resume_parsing": NodeDefinition(
        category="resume_parsing",
        domain="human_resources",
        label="Resume Parsing",
        description="Extract factual candidate profile details from supplied resume content",
        icon="RESUME",
        color="#38bdf8",
        handler="resume_parser",
        optional_config_fields=("prompt",),
        accepts_structured_input=True,
        produces_structured_output=True,
    ),
    "candidate_screening": NodeDefinition(
        category="candidate_screening",
        domain="human_resources",
        label="Candidate Screening",
        description="Assess candidate evidence against explicit job requirements with mandatory human review",
        icon="SCREEN",
        color="#818cf8",
        handler="candidate_screener",
        required_config_fields=("job_requirements",),
        optional_config_fields=("prompt",),
        accepts_structured_input=True,
        produces_structured_output=True,
    ),
    "interview_evaluation": NodeDefinition(
        category="interview_evaluation",
        domain="human_resources",
        label="Interview Evaluation",
        description="Assess interview evidence against explicit criteria with mandatory human review",
        icon="INTERVIEW",
        color="#a78bfa",
        handler="interview_evaluator",
        required_config_fields=("evaluation_criteria",),
        optional_config_fields=("prompt",),
        accepts_structured_input=True,
        produces_structured_output=True,
    ),
    "employee_onboarding": NodeDefinition(
        category="employee_onboarding",
        domain="human_resources",
        label="Employee Onboarding",
        description="Generate and track employee onboarding tasks, owners, due dates, and completion",
        icon="ONBOARD",
        color="#34d399",
        handler="employee_onboarder",
        required_config_fields=("onboarding_tasks",),
        accepts_structured_input=True,
        produces_structured_output=True,
    ),
    "condition": NodeDefinition(
        category="condition",
        domain="core",
        label="Condition",
        description="Check for matching text",
        icon="IF",
        color="#fbbf24",
        handler="condition",
        accepts_structured_input=True,
        produces_structured_output=True,
        required_config_fields=("condition_value",),
    ),
    "output": NodeDefinition(
        category="output",
        domain="core",
        label="Output",
        description="Return workflow results",
        icon="OUT",
        color="#34d399",
        handler="passthrough",
        accepts_structured_input=True,
        produces_structured_output=True,
    ),
}

NODE_REGISTRY: Mapping[str, NodeDefinition] = MappingProxyType(
    _DEFINITIONS
)


def get_node_definition(category: str) -> NodeDefinition | None:
    """Return a node definition, or None for an unsupported category."""
    return NODE_REGISTRY.get(category)


def get_supported_node_categories() -> frozenset[str]:
    """Return all registered node category identifiers."""
    return frozenset(NODE_REGISTRY)


def get_node_defaults(category: str) -> dict[str, str]:
    """Return visual metadata compatible with the existing generator."""
    definition = get_node_definition(category)

    if definition is None:
        raise ValueError(f"Unsupported node category: {category}")

    return {
        "label": definition.label,
        "description": definition.description,
        "icon": definition.icon,
        "color": definition.color,
    }


def list_node_definitions(
    domain: str | None = None,
) -> tuple[NodeDefinition, ...]:
    """List registered definitions, optionally filtered by domain."""
    definitions = tuple(NODE_REGISTRY.values())

    if domain is None:
        return definitions

    return tuple(
        definition
        for definition in definitions
        if definition.domain == domain
    )
