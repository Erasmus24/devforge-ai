import pytest

from app.services.node_registry import (
    NODE_REGISTRY,
    get_node_definition,
    get_node_defaults,
    get_supported_node_categories,
    list_node_definitions,
)


EXPECTED_CATEGORIES = {
    "trigger",
    "gemini",
    "coding",
    "debugging",
    "testing",
    "review",
    "condition",
    "output",
    "ticket_classification",
    "sentiment_analysis",
    "escalation_assessment",
    "invoice_extraction",
    "invoice_validation",
    "transaction_categorization",
    "expense_management",
    "bank_reconciliation",
    "financial_reporting",
    "payment_approval",
    "resume_parsing",
    "candidate_screening",
    "interview_evaluation",
    "employee_onboarding",
}


def test_registry_contains_all_existing_node_categories():
    assert get_supported_node_categories() == EXPECTED_CATEGORIES


@pytest.mark.parametrize(
    ("category", "label", "description", "icon", "color"),
    [
        ("trigger", "Start", "Start a workflow", "START", "#22d3ee"),
        ("gemini", "Gemini AI", "Generate AI responses", "AI", "#60a5fa"),
        ("coding", "Coding Agent", "Generate and improve code", "</>", "#22d3ee"),
        ("debugging", "Debugging Agent", "Find and fix bugs", "BUG", "#f59e0b"),
        ("testing", "Testing Agent", "Generate software tests", "TEST", "#a78bfa"),
        ("review", "Code Review", "Review code quality", "REVIEW", "#f472b6"),
        ("condition", "Condition", "Check for matching text", "IF", "#fbbf24"),
        ("output", "Output", "Return workflow results", "OUT", "#34d399"),
        ("ticket_classification", "Ticket Classification", "Classify support tickets and assess priority", "TICKET", "#2dd4bf"),
        ("sentiment_analysis", "Sentiment Analysis", "Detect customer sentiment and assess emotional intensity", "SENTIMENT", "#a78bfa"),
        ("escalation_assessment", "Escalation Assessment", "Assess support escalation using ticket classification and customer sentiment", "ESCALATE", "#f59e0b"),
        ("invoice_extraction", "Invoice Extraction", "Extract structured invoice details from supplied text", "INVOICE", "#2dd4bf"),
        ("invoice_validation", "Invoice Validation", "Validate invoice fields and financial calculations", "VALIDATE", "#34d399"),
        ("transaction_categorization", "Transaction Categorisation", "Categorise bank transactions using configurable rules and flag uncertain matches for human review", "CATEGORIZE", "#38bdf8"),
        ("expense_management", "Expense Management", "Validate submitted expenses, flag duplicates and missing receipts for human review, and calculate totals by currency", "EXPENSE", "#34d399"),
        ("bank_reconciliation", "Bank Reconciliation", "Compare bank statement transactions with ledger records, identify matches and discrepancies, and flag unmatched or ambiguous records for human review", "RECONCILE", "#38bdf8"),
        ("financial_reporting", "Financial Reporting", "Generate read-only income, expenditure, net, and category summaries by currency for a reporting period", "REPORT", "#34d399"),
        ("payment_approval", "Payment Approval", "Create a pending payment approval request for an explicit human decision; never execute payments", "APPROVAL", "#f59e0b"),
        ("resume_parsing", "Resume Parsing", "Extract factual candidate profile details from supplied resume content", "RESUME", "#38bdf8"),
        ("candidate_screening", "Candidate Screening", "Assess candidate evidence against explicit job requirements with mandatory human review", "SCREEN", "#818cf8"),
        ("interview_evaluation", "Interview Evaluation", "Assess interview evidence against explicit criteria with mandatory human review", "INTERVIEW", "#a78bfa"),
        ("employee_onboarding", "Employee Onboarding", "Generate and track employee onboarding tasks, owners, due dates, and completion", "ONBOARD", "#34d399"),
    ],
)
def test_existing_visual_metadata_is_preserved(
    category, label, description, icon, color
):
    assert get_node_defaults(category) == {
        "label": label,
        "description": description,
        "icon": icon,
        "color": color,
    }


def test_node_definition_contains_domain_metadata():
    assert get_node_definition("coding").domain == "software_engineering"
    assert get_node_definition("trigger").domain == "core"
    assert get_node_definition("gemini").domain == "general"
    assert get_node_definition("ticket_classification").domain == "customer_support"
    assert get_node_definition("sentiment_analysis").domain == "customer_support"
    assert get_node_definition("escalation_assessment").domain == "customer_support"
    assert get_node_definition("invoice_extraction").domain == "finance"
    assert get_node_definition("invoice_validation").domain == "finance"
    assert get_node_definition("transaction_categorization").domain == "finance"
    assert get_node_definition("expense_management").domain == "finance"
    assert get_node_definition("bank_reconciliation").domain == "finance"
    assert get_node_definition("financial_reporting").domain == "finance"
    assert get_node_definition("payment_approval").domain == "finance"


    assert get_node_definition("resume_parsing").domain == "human_resources"
    assert get_node_definition("candidate_screening").domain == "human_resources"
    assert get_node_definition("interview_evaluation").domain == "human_resources"
    assert get_node_definition("employee_onboarding").domain == "human_resources"
@pytest.mark.parametrize(
    ("category", "handler"),
    [
        ("trigger", "passthrough"),
        ("gemini", "llm"),
        ("coding", "coding_agent"),
        ("debugging", "debugging_agent"),
        ("testing", "testing_agent"),
        ("review", "code_review_agent"),
        ("condition", "condition"),
        ("output", "passthrough"),
        ("ticket_classification", "ticket_classifier"),
        ("sentiment_analysis", "sentiment_analyzer"),
        ("escalation_assessment", "escalation_assessor"),
        ("invoice_extraction", "invoice_extractor"),
        ("invoice_validation", "invoice_validator"),
        ("transaction_categorization", "transaction_categorizer"),
        ("expense_management", "expense_manager"),
        ("bank_reconciliation", "bank_reconciler"),
        ("financial_reporting", "financial_reporting"),
        ("payment_approval", "payment_approval"),
        ("resume_parsing", "resume_parser"),
        ("candidate_screening", "candidate_screener"),
        ("interview_evaluation", "interview_evaluator"),
        ("employee_onboarding", "employee_onboarder"),
    ],
)
def test_existing_nodes_declare_execution_handlers(category, handler):
    assert get_node_definition(category).handler == handler


def test_existing_nodes_declare_text_input_and_output():
    for definition in list_node_definitions():
        assert definition.input_type == "text"
        assert definition.output_type == "text"


def test_condition_declares_required_configuration():
    definition = get_node_definition("condition")

    assert definition.required_config_fields == ("condition_value",)
    assert definition.optional_config_fields == ()


@pytest.mark.parametrize(
    "category",
    ["gemini", "coding", "debugging", "testing", "review"],
)
def test_ai_nodes_declare_optional_prompt_configuration(category):
    definition = get_node_definition(category)

    assert definition.required_config_fields == ()
    assert definition.optional_config_fields == ("prompt",)


def test_passthrough_nodes_have_no_configuration_requirements():
    for category in ("trigger", "output"):
        definition = get_node_definition(category)

        assert definition.required_config_fields == ()
        assert definition.optional_config_fields == ()


def test_unknown_category_returns_none():
    assert get_node_definition("unknown") is None


def test_unknown_category_defaults_raise_value_error():
    with pytest.raises(ValueError, match="Unsupported node category"):
        get_node_defaults("unknown")


def test_registry_cannot_be_modified():
    with pytest.raises(TypeError):
        NODE_REGISTRY["new_node"] = get_node_definition("coding")


def test_node_definitions_are_immutable():
    definition = get_node_definition("coding")

    with pytest.raises((AttributeError, TypeError)):
        definition.label = "Changed"


def test_domain_filter_returns_only_matching_definitions():
    definitions = list_node_definitions("software_engineering")

    assert {definition.category for definition in definitions} == {
        "coding",
        "debugging",
        "testing",
        "review",
    }


def test_listing_without_domain_returns_all_definitions():
    assert len(list_node_definitions()) == 22


def test_unknown_domain_returns_empty_tuple():
    assert list_node_definitions("unknown_domain") == ()

def test_finance_domain_contains_invoice_and_transaction_nodes():
    definitions = list_node_definitions("finance")

    assert {definition.category for definition in definitions} == {
        "invoice_extraction",
        "invoice_validation",
        "transaction_categorization",
        "expense_management",
        "bank_reconciliation",
        "financial_reporting",
    "payment_approval",
        "payment_approval",
    }

    extraction = get_node_definition("invoice_extraction")
    assert extraction.optional_config_fields == ("prompt",)
    assert extraction.required_config_fields == ()

    validation = get_node_definition("invoice_validation")
    assert validation.optional_config_fields == ()
    assert validation.required_config_fields == ()

    categorization = get_node_definition("transaction_categorization")
    assert categorization.optional_config_fields == ("categories",)
    assert categorization.required_config_fields == ()

    expense = get_node_definition("expense_management")
    assert expense.optional_config_fields == ()
    assert expense.required_config_fields == ()

    reconciliation = get_node_definition("bank_reconciliation")
    assert reconciliation.optional_config_fields == ()
    assert reconciliation.required_config_fields == ()

    reporting = get_node_definition("financial_reporting")
    assert reporting.optional_config_fields == ()
    assert reporting.required_config_fields == ()

    approval = get_node_definition("payment_approval")
    assert approval.optional_config_fields == ()
    assert approval.required_config_fields == ()


def test_human_resources_domain_contains_resume_candidate_and_interview_nodes():
    definitions = list_node_definitions("human_resources")

    assert {definition.category for definition in definitions} == {
        "resume_parsing",
        "candidate_screening",
        "interview_evaluation",
        "employee_onboarding",
    }

    resume_definition = get_node_definition("resume_parsing")
    assert resume_definition.optional_config_fields == ("prompt",)
    assert resume_definition.required_config_fields == ()

    screening_definition = get_node_definition("candidate_screening")
    assert screening_definition.optional_config_fields == ("prompt",)
    assert screening_definition.required_config_fields == ("job_requirements",)

    interview_definition = get_node_definition("interview_evaluation")
    assert interview_definition.optional_config_fields == ("prompt",)
    assert interview_definition.required_config_fields == ("evaluation_criteria",)

def test_customer_support_domain_contains_ticket_classification():
    definitions = list_node_definitions("customer_support")

    assert {definition.category for definition in definitions} == {
        "ticket_classification",
        "sentiment_analysis",
        "escalation_assessment",
    }

    definition = get_node_definition("ticket_classification")
    assert definition.optional_config_fields == ("prompt",)
    assert definition.required_config_fields == ()

    sentiment_definition = get_node_definition("sentiment_analysis")
    assert sentiment_definition.optional_config_fields == ("prompt",)
    assert sentiment_definition.required_config_fields == ()

@pytest.mark.parametrize(
    "category",
    ["trigger", "condition", "output"],
)
def test_core_nodes_declare_structured_data_capabilities(category):
    definition = get_node_definition(category)

    assert definition.accepts_structured_input is True
    assert definition.produces_structured_output is True


@pytest.mark.parametrize(
    "category",
    ["gemini", "coding", "debugging", "testing", "review"],
)
def test_existing_ai_nodes_default_to_text_only_capabilities(category):
    definition = get_node_definition(category)

    assert definition.accepts_structured_input is False
    assert definition.produces_structured_output is False
def test_ticket_classification_declares_structured_data_capabilities():
    definition = get_node_definition("ticket_classification")

    assert definition.accepts_structured_input is True
    assert definition.produces_structured_output is True

@pytest.mark.parametrize(
    "category",
    ["invoice_extraction", "invoice_validation", "transaction_categorization", "expense_management", "bank_reconciliation", "financial_reporting", "payment_approval", "resume_parsing", "candidate_screening", "interview_evaluation", "employee_onboarding"],
)
def test_finance_nodes_declare_structured_data_capabilities(category):
    definition = get_node_definition(category)

    assert definition.accepts_structured_input is True
    assert definition.produces_structured_output is True


def test_escalation_assessment_declares_structured_data_capabilities():
    definition = get_node_definition("escalation_assessment")

    assert definition.accepts_structured_input is True
    assert definition.produces_structured_output is True
    assert definition.required_config_fields == ()
    assert definition.optional_config_fields == ()
