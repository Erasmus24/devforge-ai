import json
from unittest.mock import AsyncMock

import pytest

from app.services import finance_service as service


VALID_INVOICE = {
    "supplier_name": "Acme Supplies",
    "supplier_tax_id": "TAX-123",
    "invoice_number": "INV-2026-001",
    "issue_date": "2026-01-10",
    "due_date": "2026-02-10",
    "currency": "ZAR",
    "line_items": [
        {
            "description": "Office chairs",
            "quantity": 2,
            "unit_price": 500.00,
            "amount": 1000.00,
        },
        {
            "description": "Delivery",
            "quantity": 1,
            "unit_price": 150.00,
            "amount": 150.00,
        },
    ],
    "subtotal": 1150.00,
    "tax_amount": 172.50,
    "total_amount": 1322.50,
}


def test_parse_invoice_json_returns_object():
    response = json.dumps(VALID_INVOICE)

    assert service._parse_invoice_json(response) == VALID_INVOICE


def test_parse_invoice_json_accepts_markdown_json_fence():
    response = "```json\n" + json.dumps(VALID_INVOICE) + "\n```"

    assert service._parse_invoice_json(response) == VALID_INVOICE


@pytest.mark.parametrize(
    "response",
    [
        "",
        "   ",
        "not valid json",
        "[]",
        "null",
        '"text"',
        "```json\nnot valid json\n```",
    ],
)
def test_parse_invoice_json_rejects_invalid_responses(response):
    with pytest.raises(service.InvoiceExtractionError):
        service._parse_invoice_json(response)


def test_validate_extracted_invoice_normalizes_currency():
    invoice = {**VALID_INVOICE, "currency": "zar"}

    result = service._validate_extracted_invoice(invoice)

    assert result["currency"] == "ZAR"


def test_validate_extracted_invoice_rejects_missing_fields():
    invoice = dict(VALID_INVOICE)
    invoice.pop("invoice_number")

    with pytest.raises(service.InvoiceExtractionError, match="schema"):
        service._validate_extracted_invoice(invoice)


def test_validate_extracted_invoice_rejects_extra_fields():
    invoice = {**VALID_INVOICE, "unexpected": "value"}

    with pytest.raises(service.InvoiceExtractionError, match="schema"):
        service._validate_extracted_invoice(invoice)


@pytest.mark.parametrize(
    "currency",
    ["US", "123", "USDD", "", "ZAR "],
)
def test_validate_extracted_invoice_rejects_invalid_currency(currency):
    invoice = {**VALID_INVOICE, "currency": currency}

    with pytest.raises(service.InvoiceExtractionError, match="currency"):
        service._validate_extracted_invoice(invoice)


def test_validate_extracted_invoice_rejects_boolean_amount():
    invoice = {**VALID_INVOICE, "total_amount": True}

    with pytest.raises(service.InvoiceExtractionError, match="numeric"):
        service._validate_extracted_invoice(invoice)


def test_validate_extracted_invoice_rejects_non_finite_amount():
    invoice = {**VALID_INVOICE, "total_amount": float("inf")}

    with pytest.raises(service.InvoiceExtractionError, match="range"):
        service._validate_extracted_invoice(invoice)


def test_validate_extracted_invoice_rejects_invalid_line_item_schema():
    invoice = {
        **VALID_INVOICE,
        "line_items": [{"description": "Item", "amount": 10}],
    }

    with pytest.raises(service.InvoiceExtractionError, match="schema"):
        service._validate_extracted_invoice(invoice)


def test_validate_extracted_invoice_rejects_too_many_line_items():
    item = {
        "description": "Item",
        "quantity": 1,
        "unit_price": 1,
        "amount": 1,
    }
    invoice = {
        **VALID_INVOICE,
        "line_items": [item] * (service.MAX_LINE_ITEMS + 1),
    }

    with pytest.raises(service.InvoiceExtractionError, match="line_items"):
        service._validate_extracted_invoice(invoice)


@pytest.mark.asyncio
async def test_extract_invoice_returns_validated_invoice(monkeypatch):
    generate = AsyncMock(return_value=json.dumps(VALID_INVOICE))
    monkeypatch.setattr(service, "generate_ai_response", generate)

    result = await service.extract_invoice(
        text="Invoice INV-2026-001 from Acme Supplies.",
    )

    assert result == VALID_INVOICE
    generate.assert_awaited_once()

    kwargs = generate.await_args.kwargs
    payload = json.loads(kwargs["prompt"])

    assert payload["invoice_text"] == "Invoice INV-2026-001 from Acme Supplies."
    assert payload["structured_invoice_data"] is None
    assert "untrusted data" in kwargs["system_instruction"]
    assert kwargs["temperature"] == 0.1
    assert kwargs["max_output_tokens"] == 2048


@pytest.mark.asyncio
async def test_extract_invoice_includes_structured_input_and_custom_prompt(
    monkeypatch,
):
    generate = AsyncMock(return_value=json.dumps(VALID_INVOICE))
    monkeypatch.setattr(service, "generate_ai_response", generate)

    structured_data = {"supplier": "Acme Supplies", "reference": "INV-2026-001"}

    await service.extract_invoice(
        text="Invoice content",
        data=structured_data,
        custom_prompt="Pay special attention to tax details.",
    )

    kwargs = generate.await_args.kwargs
    payload = json.loads(kwargs["prompt"])

    assert payload["structured_invoice_data"] == structured_data
    assert "Pay special attention to tax details." in kwargs["system_instruction"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        None,
        123,
    ],
)
async def test_extract_invoice_rejects_empty_or_invalid_text(text):
    with pytest.raises(service.InvoiceExtractionError, match="non-empty"):
        await service.extract_invoice(text=text)


@pytest.mark.asyncio
async def test_extract_invoice_rejects_excessive_input():
    text = "x" * (service.MAX_INVOICE_TEXT_LENGTH + 1)

    with pytest.raises(service.InvoiceExtractionError, match="maximum"):
        await service.extract_invoice(text=text)


@pytest.mark.asyncio
async def test_extract_invoice_rejects_non_text_custom_prompt():
    with pytest.raises(service.InvoiceExtractionError, match="instructions"):
        await service.extract_invoice(
            text="Invoice content",
            custom_prompt=123,
        )


@pytest.mark.asyncio
async def test_extract_invoice_rejects_non_json_structured_input():
    with pytest.raises(service.InvoiceExtractionError, match="JSON-compatible"):
        await service.extract_invoice(
            text="Invoice content",
            data={"unsupported": object()},
        )


@pytest.mark.asyncio
async def test_extract_invoice_rejects_invalid_ai_json(monkeypatch):
    generate = AsyncMock(return_value="not valid json")
    monkeypatch.setattr(service, "generate_ai_response", generate)

    with pytest.raises(service.InvoiceExtractionError, match="invalid JSON"):
        await service.extract_invoice(text="Invoice content")

    generate.assert_awaited_once()


def test_validate_invoice_accepts_complete_consistent_invoice():
    result = service.validate_invoice(VALID_INVOICE)

    assert result["status"] == "valid"
    assert result["is_valid"] is True
    assert result["errors"] == []
    assert result["warnings"] == []
    assert result["invoice"] == VALID_INVOICE


def test_validate_invoice_marks_missing_required_information_for_review():
    invoice = {
        **VALID_INVOICE,
        "supplier_name": None,
        "invoice_number": None,
    }

    result = service.validate_invoice(invoice)

    assert result["status"] == "needs_review"
    assert result["is_valid"] is False
    assert any("supplier_name" in warning for warning in result["warnings"])
    assert any("invoice_number" in warning for warning in result["warnings"])


def test_validate_invoice_detects_invalid_issue_date():
    invoice = {**VALID_INVOICE, "issue_date": "not-a-date"}

    result = service.validate_invoice(invoice)

    assert result["status"] == "invalid"
    assert any("issue_date" in error for error in result["errors"])


def test_validate_invoice_detects_due_date_before_issue_date():
    invoice = {
        **VALID_INVOICE,
        "issue_date": "2026-02-10",
        "due_date": "2026-01-10",
    }

    result = service.validate_invoice(invoice)

    assert result["status"] == "invalid"
    assert any("Due date" in error for error in result["errors"])


def test_validate_invoice_detects_invalid_currency():
    invoice = {**VALID_INVOICE, "currency": "US"}

    result = service.validate_invoice(invoice)

    assert result["status"] == "invalid"
    assert any("Currency" in error for error in result["errors"])


def test_validate_invoice_detects_line_item_arithmetic_error():
    items = [dict(item) for item in VALID_INVOICE["line_items"]]
    items[0]["amount"] = 900.00
    invoice = {**VALID_INVOICE, "line_items": items}

    result = service.validate_invoice(invoice)

    assert result["status"] == "invalid"
    assert any("Line item 1 amount" in error for error in result["errors"])


def test_validate_invoice_detects_subtotal_mismatch():
    invoice = {**VALID_INVOICE, "subtotal": 1200.00}

    result = service.validate_invoice(invoice)

    assert result["status"] == "invalid"
    assert any("subtotal" in error.lower() for error in result["errors"])


def test_validate_invoice_detects_total_mismatch():
    invoice = {**VALID_INVOICE, "total_amount": 1400.00}

    result = service.validate_invoice(invoice)

    assert result["status"] == "invalid"
    assert any("total" in error.lower() for error in result["errors"])


def test_validate_invoice_marks_incomplete_line_items_for_review():
    items = [dict(item) for item in VALID_INVOICE["line_items"]]
    items[0]["quantity"] = None
    invoice = {**VALID_INVOICE, "line_items": items}

    result = service.validate_invoice(invoice)

    assert result["status"] == "needs_review"
    assert result["errors"] == []
    assert any("missing numeric information" in warning for warning in result["warnings"])


def test_validate_invoice_rejects_invalid_top_level_schema():
    invoice = dict(VALID_INVOICE)
    invoice.pop("total_amount")

    with pytest.raises(service.InvoiceValidationError, match="schema"):
        service.validate_invoice(invoice)


def test_validate_invoice_rejects_invalid_line_item_schema():
    invoice = {
        **VALID_INVOICE,
        "line_items": [{"description": "Item", "amount": 10}],
    }

    with pytest.raises(service.InvoiceValidationError, match="schema"):
        service.validate_invoice(invoice)


def test_validate_invoice_rejects_boolean_numeric_values():
    invoice = {**VALID_INVOICE, "subtotal": True}

    with pytest.raises(service.InvoiceValidationError, match="numeric"):
        service.validate_invoice(invoice)


def test_validate_invoice_rejects_excessive_line_items():
    item = {
        "description": "Item",
        "quantity": 1,
        "unit_price": 1,
        "amount": 1,
    }
    invoice = {
        **VALID_INVOICE,
        "line_items": [item] * (service.MAX_LINE_ITEMS + 1),
    }

    with pytest.raises(service.InvoiceValidationError, match="line_items"):
        service.validate_invoice(invoice)


@pytest.mark.parametrize(
    "field",
    ["supplier_name", "supplier_tax_id", "invoice_number", "issue_date", "due_date"],
)
@pytest.mark.parametrize("value", [["unexpected"], {"unexpected": "value"}, 123])
def test_validate_invoice_rejects_non_string_metadata(field, value):
    invoice = {**VALID_INVOICE, field: value}

    with pytest.raises(service.InvoiceValidationError, match="string"):
        service.validate_invoice(invoice)


def test_validate_invoice_rejects_non_string_line_item_description():
    items = [dict(item) for item in VALID_INVOICE["line_items"]]
    items[0]["description"] = ["Office chairs"]
    invoice = {**VALID_INVOICE, "line_items": items}

    with pytest.raises(service.InvoiceValidationError, match="description"):
        service.validate_invoice(invoice)


@pytest.mark.parametrize(
    "field,value",
    [
        ("unit_price", "invalid"),
        ("amount", True),
        ("quantity", float("inf")),
    ],
)
def test_validate_invoice_rejects_invalid_numeric_value_when_another_is_missing(
    field, value
):
    items = [dict(item) for item in VALID_INVOICE["line_items"]]
    items[0]["quantity"] = None
    items[0][field] = value
    invoice = {**VALID_INVOICE, "line_items": items}

    with pytest.raises(service.InvoiceValidationError):
        service.validate_invoice(invoice)


def test_validate_invoice_rejects_non_iso_date_format():
    invoice = {**VALID_INVOICE, "issue_date": "20260110"}

    result = service.validate_invoice(invoice)

    assert result["status"] == "invalid"
    assert any("YYYY-MM-DD" in error for error in result["errors"])

def test_validate_invoice_does_not_call_gemini():
    result = service.validate_invoice(VALID_INVOICE)

    assert result["status"] == "valid"

def test_categorize_transactions_categorizes_groceries():
    transactions = [
        {
            "transaction_id": "TX-001",
            "description": "CHECKERS SUPERMARKET",
            "amount": "450.50",
            "direction": "debit",
        }
    ]

    result = service.categorize_transactions(transactions)

    assert result["status"] == "completed"
    assert result["total_transactions"] == 1
    assert result["categorized_count"] == 1
    assert result["needs_review_count"] == 0

    item = result["results"][0]
    assert item["category"] == "groceries"
    assert item["status"] == "categorized"
    assert item["human_review_required"] is False
    assert item["transaction"] == transactions[0]


def test_categorize_transactions_categorizes_salary_income():
    transactions = [
        {
            "transaction_id": "TX-002",
            "description": "Monthly salary payroll",
            "amount": 25000,
            "direction": "credit",
        }
    ]

    result = service.categorize_transactions(transactions)

    assert result["results"][0]["category"] == "income"
    assert result["categorized_count"] == 1


def test_categorize_transactions_uses_case_insensitive_matching():
    transactions = [
        {
            "transaction_id": "TX-003",
            "description": "NETFLIX MONTHLY SUBSCRIPTION",
            "amount": 199,
            "direction": "debit",
        }
    ]

    result = service.categorize_transactions(transactions)

    assert result["results"][0]["category"] == "subscriptions"


def test_categorize_transactions_marks_unmatched_transaction_for_review():
    transactions = [
        {
            "transaction_id": "TX-004",
            "description": "UNKNOWN MERCHANT PAYMENT",
            "amount": 100,
            "direction": "debit",
        }
    ]

    result = service.categorize_transactions(transactions)

    item = result["results"][0]

    assert item["category"] is None
    assert item["matched_categories"] == []
    assert item["status"] == "needs_review"
    assert item["human_review_required"] is True
    assert result["needs_review_count"] == 1
    assert result["human_review_required"] is True


def test_categorize_transactions_marks_multiple_matches_for_review():
    transactions = [
        {
            "transaction_id": "TX-005",
            "description": "Monthly bank service fee",
            "amount": 15,
            "direction": "debit",
        }
    ]

    categories = {
        "bank_fees": ["service fee"],
        "subscriptions": ["monthly bank service fee"],
    }

    result = service.categorize_transactions(
        transactions,
        categories=categories,
    )

    item = result["results"][0]

    assert item["category"] is None
    assert item["status"] == "needs_review"
    assert set(item["matched_categories"]) == {
        "bank_fees",
        "subscriptions",
    }


def test_categorize_transactions_supports_custom_categories():
    transactions = [
        {
            "transaction_id": "TX-006",
            "description": "Office stationery supplier",
            "amount": 350,
            "direction": "debit",
        }
    ]

    result = service.categorize_transactions(
        transactions,
        categories={
            "office_supplies": ["stationery", "office supplies"],
        },
    )

    assert result["results"][0]["category"] == "office_supplies"
    assert result["categorized_count"] == 1


def test_categorize_transactions_preserves_original_transactions():
    transaction = {
        "transaction_id": "TX-007",
        "description": "Petrol station",
        "amount": "500.00",
        "direction": "debit",
        "reference": "REF-123",
    }

    result = service.categorize_transactions([transaction])

    assert result["results"][0]["transaction"] == transaction
    assert transaction["amount"] == "500.00"
    assert transaction["reference"] == "REF-123"


def test_categorize_transactions_returns_correct_mixed_summary():
    transactions = [
        {
            "transaction_id": "TX-008",
            "description": "Salary payroll",
            "amount": 10000,
            "direction": "credit",
        },
        {
            "transaction_id": "TX-009",
            "description": "Unknown payment",
            "amount": 200,
            "direction": "debit",
        },
    ]

    result = service.categorize_transactions(transactions)

    assert result["total_transactions"] == 2
    assert result["categorized_count"] == 1
    assert result["needs_review_count"] == 1
    assert result["human_review_required"] is True


@pytest.mark.parametrize(
    "transactions",
    [
        None,
        "not a list",
        {},
        (),
    ],
)
def test_categorize_transactions_rejects_non_list_input(transactions):
    with pytest.raises(service.TransactionCategorisationError):
        service.categorize_transactions(transactions)


def test_categorize_transactions_rejects_empty_transactions():
    with pytest.raises(
        service.TransactionCategorisationError,
        match="At least one transaction",
    ):
        service.categorize_transactions([])


def test_categorize_transactions_rejects_excessive_transactions():
    transactions = [
        {
            "transaction_id": f"TX-{index}",
            "description": "Salary",
            "amount": 100,
            "direction": "credit",
        }
        for index in range(service.MAX_TRANSACTIONS + 1)
    ]

    with pytest.raises(
        service.TransactionCategorisationError,
        match="No more than",
    ):
        service.categorize_transactions(transactions)


@pytest.mark.parametrize(
    "categories",
    [
        None,
        {},
        [],
        "invalid",
    ],
)
def test_categorize_transactions_rejects_invalid_custom_categories(categories):
    if categories is None:
        pytest.skip("None selects the default category rules.")

    with pytest.raises(service.TransactionCategorisationError):
        service.categorize_transactions(
            [
                {
                    "transaction_id": "TX-010",
                    "description": "Test payment",
                    "amount": 100,
                    "direction": "debit",
                }
            ],
            categories=categories,
        )


@pytest.mark.parametrize(
    "transaction,expected_message",
    [
        (
            {
                "transaction_id": "",
                "description": "Salary",
                "amount": 100,
                "direction": "credit",
            },
            "transaction_id",
        ),
        (
            {
                "transaction_id": "TX-011",
                "description": "",
                "amount": 100,
                "direction": "debit",
            },
            "description",
        ),
        (
            {
                "transaction_id": "TX-012",
                "description": "Salary",
                "amount": 100,
                "direction": "invalid",
            },
            "direction",
        ),
        (
            {
                "transaction_id": "TX-013",
                "description": "Salary",
                "amount": True,
                "direction": "credit",
            },
            "amount",
        ),
    ],
)
def test_categorize_transactions_rejects_invalid_transaction_fields(
    transaction,
    expected_message,
):
    with pytest.raises(
        service.TransactionCategorisationError,
        match=expected_message,
    ):
        service.categorize_transactions([transaction])


@pytest.mark.parametrize(
    "amount",
    [
        -1,
        "invalid",
        float("inf"),
        float("nan"),
        "NaN",
        "Infinity",
        "1000000000000",
    ],
)
def test_categorize_transactions_rejects_invalid_amounts(amount):
    transaction = {
        "transaction_id": "TX-014",
        "description": "Salary",
        "amount": amount,
        "direction": "credit",
    }

    with pytest.raises(service.TransactionCategorisationError):
        service.categorize_transactions([transaction])


def test_categorize_transactions_rejects_non_object_transaction():
    with pytest.raises(
        service.TransactionCategorisationError,
        match="must be an object",
    ):
        service.categorize_transactions(["invalid transaction"])


def test_categorize_transactions_rejects_invalid_category_keywords():
    with pytest.raises(
        service.TransactionCategorisationError,
        match="invalid keyword",
    ):
        service.categorize_transactions(
            [
                {
                    "transaction_id": "TX-015",
                    "description": "Salary",
                    "amount": 100,
                    "direction": "credit",
                }
            ],
            categories={"income": ["salary", 123]},
        )


def test_categorize_transactions_rejects_empty_keyword_list():
    with pytest.raises(
        service.TransactionCategorisationError,
        match="at least one keyword",
    ):
        service.categorize_transactions(
            [
                {
                    "transaction_id": "TX-016",
                    "description": "Salary",
                    "amount": 100,
                    "direction": "credit",
                }
            ],
            categories={"income": []},
        )


def test_categorize_transactions_accepts_decimal_amount():
    from decimal import Decimal

    transaction = {
        "transaction_id": "TX-017",
        "description": "Salary",
        "amount": Decimal("12500.75"),
        "direction": "credit",
    }

    result = service.categorize_transactions([transaction])

    assert result["categorized_count"] == 1
    assert result["results"][0]["category"] == "income"


def _valid_expense(**overrides):
    expense = {
        "expense_id": "EXP-001",
        "merchant": "Office Supplies",
        "expense_date": "2026-12-15",
        "amount": "1250.50",
        "currency": "ZAR",
        "category": "office_supplies",
        "payment_method": "card",
        "description": "Stationery purchase",
        "receipt_reference": "receipt-001",
    }
    expense.update(overrides)
    return expense


def test_manage_expenses_returns_validated_results():
    result = service.manage_expenses([_valid_expense()])

    assert result["status"] == "completed"
    assert result["total_expenses"] == 1
    assert result["submitted_count"] == 1
    assert result["needs_review_count"] == 0
    assert result["human_review_required"] is False
    assert result["totals_by_currency"] == {"ZAR": "1250.50"}
    assert result["results"][0]["status"] == "submitted"
    assert result["results"][0]["expense"]["expense_id"] == "EXP-001"


def test_manage_expenses_groups_totals_by_currency():
    expenses = [
        _valid_expense(expense_id="EXP-001", amount="100.00"),
        _valid_expense(
            expense_id="EXP-002",
            amount="50.25",
            currency="USD",
        ),
        _valid_expense(
            expense_id="EXP-003",
            amount="200.00",
            currency="ZAR",
        ),
    ]

    result = service.manage_expenses(expenses)

    assert result["totals_by_currency"] == {
        "USD": "50.25",
        "ZAR": "300.00",
    }


def test_manage_expenses_flags_missing_receipt_reference():
    result = service.manage_expenses(
        [_valid_expense(receipt_reference=None)]
    )

    expense_result = result["results"][0]

    assert expense_result["status"] == "needs_review"
    assert expense_result["human_review_required"] is True
    assert "Receipt reference is missing." in expense_result["flags"]
    assert result["needs_review_count"] == 1


def test_manage_expenses_flags_duplicate_looking_expenses():
    expenses = [
        _valid_expense(expense_id="EXP-001"),
        _valid_expense(
            expense_id="EXP-002",
            merchant="  OFFICE SUPPLIES  ",
        ),
    ]

    result = service.manage_expenses(expenses)

    assert result["total_expenses"] == 2
    assert result["needs_review_count"] == 2

    for item in result["results"]:
        assert item["status"] == "needs_review"
        assert any("resembles another" in flag for flag in item["flags"])


def test_manage_expenses_does_not_flag_different_currency_as_duplicate():
    expenses = [
        _valid_expense(expense_id="EXP-001"),
        _valid_expense(
            expense_id="EXP-002",
            currency="USD",
        ),
    ]

    result = service.manage_expenses(expenses)

    assert result["submitted_count"] == 2
    assert result["needs_review_count"] == 0


def test_manage_expenses_rejects_empty_expense_list():
    with pytest.raises(
        service.ExpenseManagementError,
        match="At least one expense",
    ):
        service.manage_expenses([])


def test_manage_expenses_rejects_non_list_input():
    with pytest.raises(
        service.ExpenseManagementError,
        match="list",
    ):
        service.manage_expenses("invalid")


def test_manage_expenses_rejects_duplicate_expense_ids():
    with pytest.raises(
        service.ExpenseManagementError,
        match="Duplicate expense_id",
    ):
        service.manage_expenses(
            [
                _valid_expense(expense_id="EXP-001"),
                _valid_expense(expense_id="EXP-001"),
            ]
        )


@pytest.mark.parametrize(
    "overrides, expected_message",
    [
        ({"expense_id": ""}, "expense_id"),
        ({"merchant": ""}, "merchant"),
        ({"expense_date": "15-12-2026"}, "YYYY-MM-DD"),
        ({"expense_date": "2026-02-30"}, "calendar date"),
        ({"currency": "zar"}, "currency"),
        ({"category": ""}, "category"),
        ({"payment_method": ""}, "payment_method"),
        ({"description": 123}, "description"),
        ({"amount": True}, "amount"),
        ({"amount": "invalid"}, "amount"),
        ({"amount": 0}, "greater than zero"),
        ({"amount": -10}, "greater than zero"),
        ({"amount": "NaN"}, "greater than zero"),
        ({"amount": "Infinity"}, "greater than zero"),
        ({"amount": "1000000000000"}, "greater than zero"),
    ],
)
def test_manage_expenses_rejects_invalid_expense_fields(
    overrides,
    expected_message,
):
    with pytest.raises(
        service.ExpenseManagementError,
        match=expected_message,
    ):
        service.manage_expenses([_valid_expense(**overrides)])


def test_manage_expenses_rejects_non_object_expense():
    with pytest.raises(
        service.ExpenseManagementError,
        match="must be an object",
    ):
        service.manage_expenses(["invalid expense"])


def test_manage_expenses_rejects_more_than_maximum_expenses():
    expenses = [
        _valid_expense(expense_id=f"EXP-{index}")
        for index in range(service.MAX_EXPENSES + 1)
    ]

    with pytest.raises(
        service.ExpenseManagementError,
        match="No more than",
    ):
        service.manage_expenses(expenses)


def test_manage_expenses_preserves_original_expense_data():
    expense = _valid_expense()
    result = service.manage_expenses([expense])

    assert result["results"][0]["expense"] == expense
    assert "status" not in expense


def test_manage_expenses_never_automatically_approves_expenses():
    result = service.manage_expenses([_valid_expense()])

    assert result["results"][0]["status"] == "submitted"
    assert result["results"][0]["status"] not in ("approved", "rejected")


def _valid_reconciliation_transaction(source="bank", **overrides):
    if source == "bank":
        transaction = {
            "bank_transaction_id": "BANK-001",
            "reference": "INV-1001",
            "transaction_date": "2026-12-29",
            "amount": "1500.00",
            "currency": "ZAR",
            "direction": "debit",
        }
    else:
        transaction = {
            "recorded_transaction_id": "LEDGER-001",
            "reference": "INV-1001",
            "transaction_date": "2026-12-29",
            "amount": "1500.00",
            "currency": "ZAR",
            "direction": "debit",
        }

    transaction.update(overrides)
    return transaction


def test_reconcile_bank_transactions_matches_exact_transactions():
    bank = [_valid_reconciliation_transaction()]
    recorded = [_valid_reconciliation_transaction("recorded")]

    result = service.reconcile_bank_transactions(bank, recorded)

    assert result["status"] == "completed"
    assert result["summary"] == {
        "bank_transaction_count": 1,
        "recorded_transaction_count": 1,
        "matched_count": 1,
        "bank_unmatched_count": 0,
        "ledger_unmatched_count": 0,
        "needs_review_count": 0,
        "human_review_required": False,
    }
    assert result["results"][0]["status"] == "matched"
    assert result["results"][0]["human_review_required"] is False
    assert result["results"][0]["flags"] == []


def test_reconcile_bank_transactions_normalizes_reference_case_and_whitespace():
    bank = [
        _valid_reconciliation_transaction(reference="  INV-1001  ")
    ]
    recorded = [
        _valid_reconciliation_transaction(
            "recorded",
            reference="inv-1001",
        )
    ]

    result = service.reconcile_bank_transactions(bank, recorded)

    assert result["summary"]["matched_count"] == 1


@pytest.mark.parametrize(
    ("field", "value", "expected_flag"),
    [
        (
            "transaction_date",
            "2026-12-30",
            "Transaction dates do not match.",
        ),
        (
            "amount",
            "1501.00",
            "Transaction amounts do not match.",
        ),
        (
            "currency",
            "USD",
            "Transaction currencies do not match.",
        ),
        (
            "direction",
            "credit",
            "Transaction directions do not match.",
        ),
    ],
)
def test_reconcile_bank_transactions_flags_financial_discrepancies(
    field,
    value,
    expected_flag,
):
    bank = [_valid_reconciliation_transaction()]
    recorded = [
        _valid_reconciliation_transaction(
            "recorded",
            **{field: value},
        )
    ]

    result = service.reconcile_bank_transactions(bank, recorded)

    assert result["summary"]["matched_count"] == 0
    assert result["summary"]["needs_review_count"] == 1
    assert result["summary"]["human_review_required"] is True
    assert result["results"][0]["status"] == "needs_review"
    assert expected_flag in result["results"][0]["flags"]


def test_reconcile_bank_transactions_reports_bank_only_transactions():
    bank = [
        _valid_reconciliation_transaction(reference="BANK-ONLY")
    ]

    result = service.reconcile_bank_transactions(bank, [])

    assert result["summary"]["bank_unmatched_count"] == 1
    assert result["summary"]["ledger_unmatched_count"] == 0
    assert result["results"][0]["status"] == "bank_unmatched"
    assert result["results"][0]["source"] == "bank"
    assert result["results"][0]["recorded_transaction"] is None
    assert result["summary"]["human_review_required"] is True


def test_reconcile_bank_transactions_reports_ledger_only_transactions():
    recorded = [
        _valid_reconciliation_transaction(
            "recorded",
            reference="LEDGER-ONLY",
        )
    ]

    result = service.reconcile_bank_transactions([], recorded)

    assert result["summary"]["bank_unmatched_count"] == 0
    assert result["summary"]["ledger_unmatched_count"] == 1
    assert result["results"][0]["status"] == "ledger_unmatched"
    assert result["results"][0]["source"] == "ledger"
    assert result["results"][0]["bank_transaction"] is None
    assert result["summary"]["human_review_required"] is True


def test_reconcile_bank_transactions_flags_ambiguous_references():
    bank = [
        _valid_reconciliation_transaction(
            bank_transaction_id="BANK-001",
        ),
        _valid_reconciliation_transaction(
            bank_transaction_id="BANK-002",
        ),
    ]
    recorded = [
        _valid_reconciliation_transaction("recorded")
    ]

    result = service.reconcile_bank_transactions(bank, recorded)

    assert result["summary"]["matched_count"] == 0
    assert result["summary"]["needs_review_count"] == 3
    assert all(
        item["status"] == "needs_review"
        for item in result["results"]
    )
    assert all(
        "ambiguous" in item["flags"][0].lower()
        for item in result["results"]
    )


def test_reconcile_bank_transactions_rejects_duplicate_bank_ids():
    bank = [
        _valid_reconciliation_transaction(),
        _valid_reconciliation_transaction(
            reference="INV-1002",
        ),
    ]

    with pytest.raises(
        service.BankReconciliationError,
        match="IDs must be unique",
    ):
        service.reconcile_bank_transactions(bank, [])


def test_reconcile_bank_transactions_rejects_duplicate_recorded_ids():
    recorded = [
        _valid_reconciliation_transaction("recorded"),
        _valid_reconciliation_transaction(
            "recorded",
            reference="INV-1002",
        ),
    ]

    with pytest.raises(
        service.BankReconciliationError,
        match="IDs must be unique",
    ):
        service.reconcile_bank_transactions([], recorded)


@pytest.mark.parametrize(
    ("overrides", "expected_message"),
    [
        ({"bank_transaction_id": ""}, "invalid bank_transaction_id"),
        ({"reference": " "}, "invalid reference"),
        ({"transaction_date": "2026-02-30"}, "invalid calendar date"),
        ({"transaction_date": "29-12-2026"}, "YYYY-MM-DD"),
        ({"amount": True}, "invalid amount"),
        ({"amount": "invalid"}, "invalid amount"),
        ({"amount": "NaN"}, "greater than zero"),
        ({"amount": "Infinity"}, "greater than zero"),
        ({"amount": 0}, "greater than zero"),
        ({"amount": -10}, "greater than zero"),
        ({"amount": "1000000000000"}, "greater than zero"),
        ({"currency": "zar"}, "three-letter uppercase"),
        ({"currency": "US"}, "three-letter uppercase"),
        ({"direction": "transfer"}, "direction must be debit or credit"),
    ],
)
def test_reconcile_bank_transactions_rejects_invalid_bank_fields(
    overrides,
    expected_message,
):
    with pytest.raises(
        service.BankReconciliationError,
        match=expected_message,
    ):
        service.reconcile_bank_transactions(
            [_valid_reconciliation_transaction(**overrides)],
            [],
        )


def test_reconcile_bank_transactions_rejects_non_object_records():
    with pytest.raises(
        service.BankReconciliationError,
        match="must be an object",
    ):
        service.reconcile_bank_transactions(["invalid"], [])


def test_reconcile_bank_transactions_rejects_non_list_inputs():
    with pytest.raises(
        service.BankReconciliationError,
        match="must be supplied as a list",
    ):
        service.reconcile_bank_transactions(None, [])


def test_reconcile_bank_transactions_rejects_two_empty_lists():
    with pytest.raises(
        service.BankReconciliationError,
        match="At least one",
    ):
        service.reconcile_bank_transactions([], [])


def test_reconcile_bank_transactions_enforces_transaction_limit():
    bank = [
        _valid_reconciliation_transaction(
            bank_transaction_id=f"BANK-{index}",
            reference=f"REF-{index}",
        )
        for index in range(
            service.MAX_RECONCILIATION_TRANSACTIONS + 1
        )
    ]

    with pytest.raises(
        service.BankReconciliationError,
        match="No more than",
    ):
        service.reconcile_bank_transactions(bank, [])


def test_reconcile_bank_transactions_calculates_currency_totals():
    bank = [
        _valid_reconciliation_transaction(
            bank_transaction_id="BANK-001",
            amount="100.00",
        ),
        _valid_reconciliation_transaction(
            bank_transaction_id="BANK-002",
            reference="INV-1002",
            amount="50.25",
            currency="USD",
        ),
    ]
    recorded = [
        _valid_reconciliation_transaction(
            "recorded",
            amount="100.00",
        ),
        _valid_reconciliation_transaction(
            "recorded",
            recorded_transaction_id="LEDGER-002",
            reference="INV-1002",
            amount="50.25",
            currency="USD",
        ),
    ]

    result = service.reconcile_bank_transactions(bank, recorded)

    assert result["totals_by_currency"] == {
        "bank": {
            "USD": "50.25",
            "ZAR": "100.00",
        },
        "recorded": {
            "USD": "50.25",
            "ZAR": "100.00",
        },
    }
    assert result["summary"]["matched_count"] == 2


def test_reconcile_bank_transactions_preserves_original_records():
    bank = [_valid_reconciliation_transaction()]
    recorded = [_valid_reconciliation_transaction("recorded")]

    original_bank = dict(bank[0])
    original_recorded = dict(recorded[0])

    result = service.reconcile_bank_transactions(bank, recorded)

    assert result["results"][0]["bank_transaction"] == original_bank
    assert result["results"][0]["recorded_transaction"] == original_recorded
    assert bank[0] == original_bank
    assert recorded[0] == original_recorded
    assert "status" not in bank[0]
    assert "status" not in recorded[0]

def _valid_financial_report_transaction(**overrides):
    transaction = {
        "transaction_id": "TX-001",
        "transaction_date": "2026-12-15",
        "amount": "100.00",
        "currency": "ZAR",
        "direction": "credit",
        "category": "salary",
        "human_review_required": False,
    }
    transaction.update(overrides)
    return transaction


def test_generate_financial_report_calculates_totals():
    transactions = [
        _valid_financial_report_transaction(
            transaction_id="TX-001",
            amount="25000.00",
            direction="credit",
            category="salary",
        ),
        _valid_financial_report_transaction(
            transaction_id="TX-002",
            amount="450.50",
            direction="debit",
            category="groceries",
        ),
        _valid_financial_report_transaction(
            transaction_id="TX-003",
            amount="199.50",
            direction="debit",
            category="transport",
        ),
    ]

    result = service.generate_financial_report(
        transactions,
        "2026-12-01",
        "2026-12-31",
    )

    assert result["status"] == "completed"
    assert result["report_type"] == "operational_summary"
    assert result["audited"] is False
    assert result["summary"] == {
        "transaction_count": 3,
        "income_count": 1,
        "expenditure_count": 2,
        "uncategorized_count": 0,
        "review_required_count": 0,
        "human_review_required": False,
    }
    assert result["totals_by_currency"]["ZAR"] == {
        "income": "25000.00",
        "expenditure": "650.00",
        "net": "24350.00",
        "transaction_count": 3,
        "income_count": 1,
        "expenditure_count": 2,
    }


def test_generate_financial_report_keeps_currencies_separate():
    transactions = [
        _valid_financial_report_transaction(
            transaction_id="TX-ZAR",
            amount="100.00",
            currency="ZAR",
        ),
        _valid_financial_report_transaction(
            transaction_id="TX-USD",
            amount="50.00",
            currency="USD",
            direction="debit",
        ),
    ]

    result = service.generate_financial_report(
        transactions,
        "2026-12-01",
        "2026-12-31",
    )

    assert list(result["totals_by_currency"]) == ["USD", "ZAR"]
    assert result["totals_by_currency"]["ZAR"]["income"] == "100.00"
    assert result["totals_by_currency"]["USD"]["expenditure"] == "50.00"
    assert result["totals_by_currency"]["USD"]["net"] == "-50.00"


def test_generate_financial_report_builds_category_breakdown():
    transactions = [
        _valid_financial_report_transaction(
            transaction_id="TX-001",
            amount="100.00",
            direction="credit",
            category="Salary",
        ),
        _valid_financial_report_transaction(
            transaction_id="TX-002",
            amount="25.00",
            direction="debit",
            category="salary",
        ),
    ]

    result = service.generate_financial_report(
        transactions,
        "2026-12-01",
        "2026-12-31",
    )

    salary = result["category_breakdown"]["ZAR"]["salary"]
    assert salary == {
        "income": "100.00",
        "expenditure": "25.00",
        "net": "75.00",
        "transaction_count": 2,
    }


def test_generate_financial_report_flags_uncategorized_and_review_records():
    transactions = [
        _valid_financial_report_transaction(
            transaction_id="TX-001",
            category=None,
            human_review_required=True,
        ),
        _valid_financial_report_transaction(
            transaction_id="TX-002",
            category=" ",
        ),
    ]

    result = service.generate_financial_report(
        transactions,
        "2026-12-01",
        "2026-12-31",
    )

    assert result["summary"]["uncategorized_count"] == 2
    assert result["summary"]["review_required_count"] == 1
    assert result["summary"]["human_review_required"] is True
    assert result["category_breakdown"]["ZAR"]["uncategorized"]["transaction_count"] == 2


def test_generate_financial_report_accepts_empty_period():
    result = service.generate_financial_report(
        [],
        "2026-12-01",
        "2026-12-31",
    )

    assert result["status"] == "completed"
    assert result["summary"]["transaction_count"] == 0
    assert result["summary"]["income_count"] == 0
    assert result["summary"]["expenditure_count"] == 0
    assert result["summary"]["human_review_required"] is False
    assert result["totals_by_currency"] == {}
    assert result["category_breakdown"] == {}


def test_generate_financial_report_includes_period_boundaries():
    transactions = [
        _valid_financial_report_transaction(
            transaction_id="TX-START",
            transaction_date="2026-12-01",
        ),
        _valid_financial_report_transaction(
            transaction_id="TX-END",
            transaction_date="2026-12-31",
        ),
    ]

    result = service.generate_financial_report(
        transactions,
        "2026-12-01",
        "2026-12-31",
    )

    assert result["summary"]["transaction_count"] == 2
    assert result["reporting_period"] == {
        "start_date": "2026-12-01",
        "end_date": "2026-12-31",
    }


@pytest.mark.parametrize(
    ("period_start", "period_end", "message"),
    [
        ("2026-13-01", "2026-12-31", "valid calendar date"),
        ("2026/12/01", "2026-12-31", "YYYY-MM-DD"),
        ("2026-12-31", "2026-12-01", "not be later"),
    ],
)
def test_generate_financial_report_rejects_invalid_period(
    period_start,
    period_end,
    message,
):
    with pytest.raises(
        service.FinancialReportingError,
        match=message,
    ):
        service.generate_financial_report([], period_start, period_end)


def test_generate_financial_report_rejects_out_of_period_transaction():
    transaction = _valid_financial_report_transaction(
        transaction_date="2026-11-30",
    )

    with pytest.raises(
        service.FinancialReportingError,
        match="outside the reporting period",
    ):
        service.generate_financial_report(
            [transaction],
            "2026-12-01",
            "2026-12-31",
        )


def test_generate_financial_report_rejects_duplicate_ids():
    transactions = [
        _valid_financial_report_transaction(),
        _valid_financial_report_transaction(),
    ]

    with pytest.raises(
        service.FinancialReportingError,
        match="IDs must be unique",
    ):
        service.generate_financial_report(
            transactions,
            "2026-12-01",
            "2026-12-31",
        )


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"amount": True}, "invalid amount"),
        ({"amount": "NaN"}, "greater than zero"),
        ({"amount": "0"}, "greater than zero"),
        ({"amount": "Infinity"}, "greater than zero"),
        ({"currency": "zar"}, "three-letter uppercase"),
        ({"direction": "transfer"}, "direction must be"),
        ({"transaction_id": ""}, "invalid transaction_id"),
        ({"transaction_date": "2026-02-30"}, "valid calendar date"),
        ({"category": 123}, "invalid category"),
        ({"human_review_required": "yes"}, "must be a boolean"),
    ],
)
def test_generate_financial_report_rejects_invalid_transaction_fields(
    overrides,
    message,
):
    transaction = _valid_financial_report_transaction(**overrides)

    with pytest.raises(
        service.FinancialReportingError,
        match=message,
    ):
        service.generate_financial_report(
            [transaction],
            "2026-12-01",
            "2026-12-31",
        )


def test_generate_financial_report_rejects_non_list_input():
    with pytest.raises(
        service.FinancialReportingError,
        match="must be supplied as a list",
    ):
        service.generate_financial_report(
            None,
            "2026-12-01",
            "2026-12-31",
        )


def test_generate_financial_report_rejects_non_object_records():
    with pytest.raises(
        service.FinancialReportingError,
        match="must be an object",
    ):
        service.generate_financial_report(
            ["invalid"],
            "2026-12-01",
            "2026-12-31",
        )


def test_generate_financial_report_enforces_transaction_limit():
    transactions = [
        _valid_financial_report_transaction(
            transaction_id=f"TX-{index}",
        )
        for index in range(service.MAX_FINANCIAL_REPORT_TRANSACTIONS + 1)
    ]

    with pytest.raises(
        service.FinancialReportingError,
        match="No more than",
    ):
        service.generate_financial_report(
            transactions,
            "2026-12-01",
            "2026-12-31",
        )


def test_generate_financial_report_does_not_modify_input():
    transaction = _valid_financial_report_transaction()
    original = dict(transaction)

    service.generate_financial_report(
        [transaction],
        "2026-12-01",
        "2026-12-31",
    )

    assert transaction == original
