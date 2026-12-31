import json

import pytest

from app.services import human_resources_service as hr


def valid_profile():
    return {
        "full_name": "Alex Morgan",
        "email": "alex@example.com",
        "phone": "+27 11 555 0100",
        "location": "Johannesburg",
        "summary": "Software developer with backend experience.",
        "skills": ["Python", "FastAPI", "SQL"],
        "qualifications": [
            {
                "qualification": "BSc Computer Science",
                "institution": "Example University",
                "year": 2020,
            }
        ],
        "work_experience": [
            {
                "job_title": "Software Developer",
                "employer": "Example Ltd",
                "start_date": "2021-01",
                "end_date": None,
                "description": "Developed backend services.",
            }
        ],
        "certifications": ["AWS Certified Cloud Practitioner"],
        "languages": ["English"],
    }


def test_parse_resume_response_returns_object():
    result = hr._parse_resume_response(
        json.dumps(valid_profile())
    )

    assert result == valid_profile()


def test_parse_resume_response_accepts_markdown_json_fence():
    response = "```json\n" + json.dumps(valid_profile()) + "\n```"

    assert hr._parse_resume_response(response) == valid_profile()


@pytest.mark.parametrize(
    "response",
    [
        "",
        "   ",
        "not json",
        "[]",
        "null",
        "```json\n{}\n",
    ],
)
def test_parse_resume_response_rejects_invalid_responses(response):
    with pytest.raises(hr.ResumeExtractionError):
        hr._parse_resume_response(response)


def test_validate_candidate_profile_returns_normalized_profile():
    profile = valid_profile()
    profile["full_name"] = "  Alex Morgan  "
    profile["skills"] = [" Python ", "FastAPI"]

    result = hr.validate_candidate_profile(profile)

    assert result["full_name"] == "Alex Morgan"
    assert result["skills"] == ["Python", "FastAPI"]


def test_validate_candidate_profile_accepts_missing_information():
    profile = valid_profile()
    profile.update(
        {
            "full_name": None,
            "email": None,
            "phone": None,
            "location": None,
            "summary": None,
            "skills": [],
            "qualifications": [],
            "work_experience": [],
            "certifications": [],
            "languages": [],
        }
    )

    result = hr.validate_candidate_profile(profile)

    assert result["full_name"] is None
    assert result["skills"] == []
    assert result["qualifications"] == []


@pytest.mark.parametrize(
    "field,value",
    [
        ("full_name", 123),
        ("email", []),
        ("phone", True),
        ("location", {}),
        ("summary", 1.5),
        ("skills", "Python"),
        ("qualifications", {}),
        ("work_experience", {}),
        ("certifications", "AWS"),
        ("languages", None),
    ],
)
def test_validate_candidate_profile_rejects_invalid_field_types(
    field,
    value,
):
    profile = valid_profile()
    profile[field] = value

    with pytest.raises(hr.ResumeValidationError):
        hr.validate_candidate_profile(profile)


def test_validate_candidate_profile_rejects_extra_fields():
    profile = valid_profile()
    profile["date_of_birth"] = "1990-01-01"

    with pytest.raises(hr.ResumeValidationError):
        hr.validate_candidate_profile(profile)


def test_validate_candidate_profile_rejects_missing_fields():
    profile = valid_profile()
    del profile["skills"]

    with pytest.raises(hr.ResumeValidationError):
        hr.validate_candidate_profile(profile)


@pytest.mark.parametrize(
    "year",
    [
        True,
        999,
        10000,
        2020.5,
        [],
    ],
)
def test_validate_candidate_profile_rejects_invalid_qualification_year(
    year,
):
    profile = valid_profile()
    profile["qualifications"][0]["year"] = year

    with pytest.raises(hr.ResumeValidationError):
        hr.validate_candidate_profile(profile)


def test_validate_candidate_profile_rejects_invalid_qualification_schema():
    profile = valid_profile()
    profile["qualifications"][0]["extra"] = "unexpected"

    with pytest.raises(hr.ResumeValidationError):
        hr.validate_candidate_profile(profile)


def test_validate_candidate_profile_rejects_invalid_experience_schema():
    profile = valid_profile()
    del profile["work_experience"][0]["employer"]

    with pytest.raises(hr.ResumeValidationError):
        hr.validate_candidate_profile(profile)


def test_validate_candidate_profile_rejects_empty_list_items():
    profile = valid_profile()
    profile["skills"] = ["Python", "  "]

    with pytest.raises(hr.ResumeValidationError):
        hr.validate_candidate_profile(profile)


def test_validate_candidate_profile_rejects_oversized_text():
    profile = valid_profile()
    profile["summary"] = "x" * 3001

    with pytest.raises(hr.ResumeValidationError):
        hr.validate_candidate_profile(profile)


def test_validate_candidate_profile_rejects_too_many_skills():
    profile = valid_profile()
    profile["skills"] = [f"Skill {index}" for index in range(101)]

    with pytest.raises(hr.ResumeValidationError):
        hr.validate_candidate_profile(profile)


@pytest.mark.asyncio
async def test_extract_resume_returns_validated_profile(monkeypatch):
    expected = valid_profile()
    captured = {}

    async def fake_generate_ai_response(**kwargs):
        captured.update(kwargs)
        return json.dumps(expected)

    monkeypatch.setattr(
        hr,
        "generate_ai_response",
        fake_generate_ai_response,
    )

    result = await hr.extract_resume(
        text="Alex Morgan. Software Developer. Python and FastAPI."
    )

    assert result == expected
    assert captured["temperature"] == 0.1
    assert captured["max_output_tokens"] == 2048
    assert "protected" in captured["system_instruction"].lower()


@pytest.mark.asyncio
async def test_extract_resume_includes_structured_input(monkeypatch):
    captured = {}

    async def fake_generate_ai_response(**kwargs):
        captured.update(kwargs)
        return json.dumps(valid_profile())

    monkeypatch.setattr(
        hr,
        "generate_ai_response",
        fake_generate_ai_response,
    )

    await hr.extract_resume(
        text="Resume text",
        data={"source": "uploaded_document"},
    )

    payload = json.loads(captured["prompt"])

    assert payload["resume_text"] == "Resume text"
    assert payload["structured_resume_data"] == {
        "source": "uploaded_document"
    }


@pytest.mark.asyncio
async def test_extract_resume_includes_custom_guidance_without_replacing_rules(
    monkeypatch,
):
    captured = {}

    async def fake_generate_ai_response(**kwargs):
        captured.update(kwargs)
        return json.dumps(valid_profile())

    monkeypatch.setattr(
        hr,
        "generate_ai_response",
        fake_generate_ai_response,
    )

    await hr.extract_resume(
        text="Resume text",
        custom_prompt="Preserve technical skill names.",
    )

    instruction = captured["system_instruction"]

    assert "Preserve technical skill names." in instruction
    assert "protected" in instruction.lower()
    assert "required schema" in instruction.lower()


@pytest.mark.asyncio
async def test_extract_resume_rejects_empty_text():
    with pytest.raises(hr.ResumeExtractionError):
        await hr.extract_resume("  ")


@pytest.mark.asyncio
async def test_extract_resume_rejects_non_string_text():
    with pytest.raises(hr.ResumeExtractionError):
        await hr.extract_resume(123)


@pytest.mark.asyncio
async def test_extract_resume_rejects_oversized_text():
    with pytest.raises(hr.ResumeExtractionError):
        await hr.extract_resume("x" * (hr.MAX_RESUME_LENGTH + 1))


@pytest.mark.asyncio
async def test_extract_resume_rejects_non_string_custom_prompt():
    with pytest.raises(hr.ResumeExtractionError):
        await hr.extract_resume(
            "Resume text",
            custom_prompt=123,
        )


@pytest.mark.asyncio
async def test_extract_resume_rejects_oversized_custom_prompt():
    with pytest.raises(hr.ResumeExtractionError):
        await hr.extract_resume(
            "Resume text",
            custom_prompt="x" * (hr.MAX_CUSTOM_PROMPT_LENGTH + 1),
        )


@pytest.mark.asyncio
async def test_extract_resume_rejects_non_json_compatible_data():
    with pytest.raises(hr.ResumeExtractionError):
        await hr.extract_resume(
            "Resume text",
            data={"invalid": object()},
        )


@pytest.mark.asyncio
async def test_extract_resume_rejects_malformed_model_response(monkeypatch):
    async def fake_generate_ai_response(**kwargs):
        return "This is not JSON"

    monkeypatch.setattr(
        hr,
        "generate_ai_response",
        fake_generate_ai_response,
    )

    with pytest.raises(hr.ResumeExtractionError):
        await hr.extract_resume("Resume text")


@pytest.mark.asyncio
async def test_extract_resume_rejects_invalid_model_schema(monkeypatch):
    profile = valid_profile()
    profile["unexpected_field"] = "not allowed"

    async def fake_generate_ai_response(**kwargs):
        return json.dumps(profile)

    monkeypatch.setattr(
        hr,
        "generate_ai_response",
        fake_generate_ai_response,
    )

    with pytest.raises(hr.ResumeValidationError):
        await hr.extract_resume("Resume text")
def valid_screening_response():
    return {
        "requirements_assessment": [
            {
                "requirement": "Python experience",
                "status": "supported",
                "evidence": ["Python"],
                "explanation": "Python is explicitly listed in the candidate skills.",
            },
            {
                "requirement": "Relevant degree",
                "status": "supported",
                "evidence": ["BSc Computer Science"],
                "explanation": "The candidate profile lists a relevant degree.",
            },
            {
                "requirement": "Cloud architecture experience",
                "status": "not_evidenced",
                "evidence": [],
                "explanation": "The supplied profile does not establish this requirement.",
            },
        ]
    }


@pytest.mark.asyncio
async def test_screen_candidate_returns_human_review_assessment(monkeypatch):
    captured = {}

    async def fake_generate_ai_response(**kwargs):
        captured.update(kwargs)
        return json.dumps(valid_screening_response())

    monkeypatch.setattr(
        hr,
        "generate_ai_response",
        fake_generate_ai_response,
    )

    result = await hr.screen_candidate(
        candidate_profile=valid_profile(),
        job_requirements=[
            "Python experience",
            "Relevant degree",
            "Cloud architecture experience",
        ],
    )

    assert result["overall_status"] == "human_review_required"
    assert len(result["requirements_assessment"]) == 3
    assert result["requirements_assessment"][0]["status"] == "supported"
    assert result["requirements_assessment"][2]["status"] == "not_evidenced"
    assert result["requirements_assessment"][2]["evidence"] == []
    assert "not an automated hiring decision" in result["recommendation"]
    assert captured["temperature"] == 0.1
    assert captured["max_output_tokens"] == 4096


@pytest.mark.asyncio
async def test_screen_candidate_excludes_personal_contact_and_location_data(
    monkeypatch,
):
    captured = {}

    async def fake_generate_ai_response(**kwargs):
        captured.update(kwargs)
        return json.dumps(valid_screening_response())

    monkeypatch.setattr(
        hr,
        "generate_ai_response",
        fake_generate_ai_response,
    )

    await hr.screen_candidate(
        candidate_profile=valid_profile(),
        job_requirements=[
            "Python experience",
            "Relevant degree",
            "Cloud architecture experience",
        ],
    )

    prompt = captured["prompt"]

    assert "Alex Morgan" not in prompt
    assert "alex@example.com" not in prompt
    assert "+27 11 555 0100" not in prompt
    assert "Johannesburg" not in prompt
    assert "Python" in prompt
    assert "BSc Computer Science" in prompt


@pytest.mark.asyncio
async def test_screen_candidate_applies_custom_screening_guidance(monkeypatch):
    captured = {}

    async def fake_generate_ai_response(**kwargs):
        captured.update(kwargs)
        return json.dumps(valid_screening_response())

    monkeypatch.setattr(
        hr,
        "generate_ai_response",
        fake_generate_ai_response,
    )

    await hr.screen_candidate(
        candidate_profile=valid_profile(),
        job_requirements=[
            "Python experience",
            "Relevant degree",
            "Cloud architecture experience",
        ],
        custom_prompt="Pay particular attention to backend development evidence.",
    )

    instruction = captured["system_instruction"]

    assert "Pay particular attention to backend development evidence." in instruction
    assert "protected characteristics" in instruction
    assert "Do not assign scores" in instruction
    assert "rank candidates" in instruction


@pytest.mark.asyncio
async def test_screen_candidate_rejects_malformed_model_response(monkeypatch):
    async def fake_generate_ai_response(**kwargs):
        return "not valid JSON"

    monkeypatch.setattr(
        hr,
        "generate_ai_response",
        fake_generate_ai_response,
    )

    with pytest.raises(hr.CandidateScreeningError):
        await hr.screen_candidate(
            valid_profile(),
            ["Python experience"],
        )


@pytest.mark.asyncio
async def test_screen_candidate_rejects_missing_requirement_assessment(monkeypatch):
    async def fake_generate_ai_response(**kwargs):
        return json.dumps(
            {
                "requirements_assessment": [],
            }
        )

    monkeypatch.setattr(
        hr,
        "generate_ai_response",
        fake_generate_ai_response,
    )

    with pytest.raises(hr.CandidateScreeningValidationError):
        await hr.screen_candidate(
            valid_profile(),
            ["Python experience"],
        )


@pytest.mark.asyncio
async def test_screen_candidate_rejects_requirement_order_changes(monkeypatch):
    async def fake_generate_ai_response(**kwargs):
        return json.dumps(
            {
                "requirements_assessment": [
                    {
                        "requirement": "Second requirement",
                        "status": "supported",
                        "evidence": ["Python"],
                        "explanation": "Evidence found.",
                    },
                    {
                        "requirement": "First requirement",
                        "status": "supported",
                        "evidence": ["FastAPI"],
                        "explanation": "Evidence found.",
                    },
                ]
            }
        )

    monkeypatch.setattr(
        hr,
        "generate_ai_response",
        fake_generate_ai_response,
    )

    with pytest.raises(hr.CandidateScreeningValidationError):
        await hr.screen_candidate(
            valid_profile(),
            ["First requirement", "Second requirement"],
        )


@pytest.mark.asyncio
async def test_screen_candidate_rejects_fabricated_evidence(monkeypatch):
    async def fake_generate_ai_response(**kwargs):
        return json.dumps(
            {
                "requirements_assessment": [
                    {
                        "requirement": "Python experience",
                        "status": "supported",
                        "evidence": ["Ten years of Python experience"],
                        "explanation": "The candidate has extensive experience.",
                    }
                ]
            }
        )

    monkeypatch.setattr(
        hr,
        "generate_ai_response",
        fake_generate_ai_response,
    )

    with pytest.raises(
        hr.CandidateScreeningValidationError,
        match="quoted from the supplied job-related candidate profile",
    ):
        await hr.screen_candidate(
            valid_profile(),
            ["Python experience"],
        )


@pytest.mark.asyncio
async def test_screen_candidate_rejects_evidence_for_not_evidenced_status(
    monkeypatch,
):
    async def fake_generate_ai_response(**kwargs):
        return json.dumps(
            {
                "requirements_assessment": [
                    {
                        "requirement": "Cloud architecture",
                        "status": "not_evidenced",
                        "evidence": ["Python"],
                        "explanation": "No cloud evidence was established.",
                    }
                ]
            }
        )

    monkeypatch.setattr(
        hr,
        "generate_ai_response",
        fake_generate_ai_response,
    )

    with pytest.raises(
        hr.CandidateScreeningValidationError,
        match="empty evidence list",
    ):
        await hr.screen_candidate(
            valid_profile(),
            ["Cloud architecture"],
        )


@pytest.mark.asyncio
async def test_screen_candidate_rejects_non_string_status(monkeypatch):
    async def fake_generate_ai_response(**kwargs):
        return json.dumps(
            {
                "requirements_assessment": [
                    {
                        "requirement": "Python experience",
                        "status": [],
                        "evidence": ["Python"],
                        "explanation": "Evidence found.",
                    }
                ]
            }
        )

    monkeypatch.setattr(
        hr,
        "generate_ai_response",
        fake_generate_ai_response,
    )

    with pytest.raises(
        hr.CandidateScreeningValidationError,
        match="invalid status",
    ):
        await hr.screen_candidate(
            valid_profile(),
            ["Python experience"],
        )


@pytest.mark.asyncio
async def test_screen_candidate_rejects_extra_response_fields(monkeypatch):
    async def fake_generate_ai_response(**kwargs):
        response = valid_screening_response()
        response["candidate_score"] = 95
        return json.dumps(response)

    monkeypatch.setattr(
        hr,
        "generate_ai_response",
        fake_generate_ai_response,
    )

    with pytest.raises(hr.CandidateScreeningValidationError):
        await hr.screen_candidate(
            valid_profile(),
            [
                "Python experience",
                "Relevant degree",
                "Cloud architecture experience",
            ],
        )


@pytest.mark.parametrize(
    "requirements",
    [
        [],
        ["  "],
        ["Python", "python"],
        [123],
        ["x" * (hr.MAX_JOB_REQUIREMENT_LENGTH + 1)],
        ["Python"] * (hr.MAX_JOB_REQUIREMENTS + 1),
    ],
)
@pytest.mark.asyncio
async def test_screen_candidate_rejects_invalid_job_requirements(requirements):
    async def unexpected_generate_ai_response(**kwargs):
        raise AssertionError("Model must not be called for invalid requirements.")

    original = hr.generate_ai_response
    hr.generate_ai_response = unexpected_generate_ai_response

    try:
        with pytest.raises(hr.CandidateScreeningError):
            await hr.screen_candidate(
                valid_profile(),
                requirements,
            )
    finally:
        hr.generate_ai_response = original


@pytest.mark.asyncio
async def test_screen_candidate_rejects_invalid_candidate_profile():
    profile = valid_profile()
    profile["unexpected_field"] = "not allowed"

    with pytest.raises(hr.CandidateScreeningError):
        await hr.screen_candidate(
            profile,
            ["Python experience"],
        )


@pytest.mark.asyncio
async def test_screen_candidate_rejects_invalid_custom_prompt():
    with pytest.raises(hr.CandidateScreeningError):
        await hr.screen_candidate(
            valid_profile(),
            ["Python experience"],
            custom_prompt=123,
        )

    with pytest.raises(hr.CandidateScreeningError):
        await hr.screen_candidate(
            valid_profile(),
            ["Python experience"],
            custom_prompt="x" * (hr.MAX_CUSTOM_PROMPT_LENGTH + 1),
        )
# Interview Evaluation tests

def valid_interview_feedback():
    return {
        "interview_stage": "Technical interview",
        "interviewer_notes": "Candidate explained the design trade-offs clearly.",
        "responses": [
            {
                "question": "How would you improve API performance?",
                "response": "I would introduce caching and review database indexes.",
            },
            {
                "question": "How do you handle production incidents?",
                "response": "I investigate logs, identify the root cause, and document the fix.",
            },
        ],
    }


def valid_interview_model_response():
    return {
        "criterion_assessments": [
            {
                "criterion": "API performance knowledge",
                "status": "demonstrated",
                "evidence": [
                    "I would introduce caching and review database indexes."
                ],
                "explanation": "The response identifies relevant performance techniques.",
            },
            {
                "criterion": "Incident management",
                "status": "partially_demonstrated",
                "evidence": [
                    "I investigate logs, identify the root cause, and document the fix."
                ],
                "explanation": "The response describes investigation and documentation but gives limited detail.",
            },
        ]
    }


@pytest.mark.asyncio
async def test_evaluate_interview_success(monkeypatch):
    model_response = valid_interview_model_response()
    captured = {}

    async def fake_generate_ai_response(**kwargs):
        captured.update(kwargs)
        return json.dumps(model_response)

    monkeypatch.setattr(hr, "generate_ai_response", fake_generate_ai_response)

    result = await hr.evaluate_interview(
        interview_feedback=valid_interview_feedback(),
        evaluation_criteria=[
            "API performance knowledge",
            "Incident management",
        ],
    )

    assert result["overall_status"] == "human_review_required"
    assert len(result["criterion_assessments"]) == 2
    assert result["criterion_assessments"][0]["status"] == "demonstrated"
    assert result["criterion_assessments"][1]["status"] == "partially_demonstrated"
    assert "not an automated hiring decision" in result["recommendation"]
    assert captured["temperature"] == 0.1
    assert captured["max_output_tokens"] == 4096
    assert "protected characteristics" in captured["system_instruction"]
    assert "Do not assign numerical scores" in captured["system_instruction"]


@pytest.mark.asyncio
async def test_evaluate_interview_passes_custom_guidance(monkeypatch):
    captured = {}

    async def fake_generate_ai_response(**kwargs):
        captured.update(kwargs)
        return json.dumps(valid_interview_model_response())

    monkeypatch.setattr(hr, "generate_ai_response", fake_generate_ai_response)

    await hr.evaluate_interview(
        interview_feedback=valid_interview_feedback(),
        evaluation_criteria=[
            "API performance knowledge",
            "Incident management",
        ],
        custom_prompt="Consider practical production experience.",
    )

    assert "Consider practical production experience." in captured["system_instruction"]
    assert "mandatory human-review safeguards" in captured["system_instruction"]


@pytest.mark.asyncio
async def test_evaluate_interview_rejects_fabricated_evidence(monkeypatch):
    model_response = valid_interview_model_response()
    model_response["criterion_assessments"][0]["evidence"] = [
        "Candidate has extensive Kubernetes experience."
    ]

    async def fake_generate_ai_response(**kwargs):
        return json.dumps(model_response)

    monkeypatch.setattr(hr, "generate_ai_response", fake_generate_ai_response)

    with pytest.raises(hr.InterviewEvaluationValidationError):
        await hr.evaluate_interview(
            interview_feedback=valid_interview_feedback(),
            evaluation_criteria=[
                "API performance knowledge",
                "Incident management",
            ],
        )


@pytest.mark.asyncio
async def test_evaluate_interview_rejects_changed_criterion_order(monkeypatch):
    model_response = valid_interview_model_response()
    model_response["criterion_assessments"].reverse()

    async def fake_generate_ai_response(**kwargs):
        return json.dumps(model_response)

    monkeypatch.setattr(hr, "generate_ai_response", fake_generate_ai_response)

    with pytest.raises(hr.InterviewEvaluationValidationError):
        await hr.evaluate_interview(
            interview_feedback=valid_interview_feedback(),
            evaluation_criteria=[
                "API performance knowledge",
                "Incident management",
            ],
        )


@pytest.mark.asyncio
async def test_evaluate_interview_rejects_invalid_status(monkeypatch):
    model_response = valid_interview_model_response()
    model_response["criterion_assessments"][0]["status"] = []

    async def fake_generate_ai_response(**kwargs):
        return json.dumps(model_response)

    monkeypatch.setattr(hr, "generate_ai_response", fake_generate_ai_response)

    with pytest.raises(hr.InterviewEvaluationValidationError):
        await hr.evaluate_interview(
            interview_feedback=valid_interview_feedback(),
            evaluation_criteria=[
                "API performance knowledge",
                "Incident management",
            ],
        )


@pytest.mark.asyncio
async def test_evaluate_interview_rejects_invalid_feedback(monkeypatch):
    called = False

    async def fake_generate_ai_response(**kwargs):
        nonlocal called
        called = True
        return json.dumps(valid_interview_model_response())

    monkeypatch.setattr(hr, "generate_ai_response", fake_generate_ai_response)

    feedback = valid_interview_feedback()
    feedback["unexpected_field"] = "must not be accepted"

    with pytest.raises(hr.InterviewEvaluationError):
        await hr.evaluate_interview(
            interview_feedback=feedback,
            evaluation_criteria=["API performance knowledge"],
        )

    assert called is False


@pytest.mark.asyncio
async def test_evaluate_interview_rejects_duplicate_criteria(monkeypatch):
    called = False

    async def fake_generate_ai_response(**kwargs):
        nonlocal called
        called = True
        return json.dumps(valid_interview_model_response())

    monkeypatch.setattr(hr, "generate_ai_response", fake_generate_ai_response)

    with pytest.raises(hr.InterviewEvaluationError):
        await hr.evaluate_interview(
            interview_feedback=valid_interview_feedback(),
            evaluation_criteria=[
                "API performance knowledge",
                " api performance knowledge ",
            ],
        )

    assert called is False


@pytest.mark.asyncio
async def test_evaluate_interview_rejects_malformed_model_response(monkeypatch):
    async def fake_generate_ai_response(**kwargs):
        return "This is not valid JSON"

    monkeypatch.setattr(hr, "generate_ai_response", fake_generate_ai_response)

    with pytest.raises(hr.InterviewEvaluationError):
        await hr.evaluate_interview(
            interview_feedback=valid_interview_feedback(),
            evaluation_criteria=[
                "API performance knowledge",
                "Incident management",
            ],
        )


@pytest.mark.asyncio
async def test_evaluate_interview_rejects_unsupported_custom_prompt(monkeypatch):
    called = False

    async def fake_generate_ai_response(**kwargs):
        nonlocal called
        called = True
        return json.dumps(valid_interview_model_response())

    monkeypatch.setattr(hr, "generate_ai_response", fake_generate_ai_response)

    with pytest.raises(hr.InterviewEvaluationError):
        await hr.evaluate_interview(
            interview_feedback=valid_interview_feedback(),
            evaluation_criteria=["API performance knowledge"],
            custom_prompt="x" * (hr.MAX_CUSTOM_PROMPT_LENGTH + 1),
        )

    assert called is False


def valid_onboarding_employee():
    return {
        "employee_id": "EMP-001",
        "employee_name": "Jordan Smith",
        "role": "Software Developer",
        "start_date": "2027-01-05",
    }


def valid_onboarding_tasks():
    return [
        {
            "task_id": "HR-001",
            "title": "Complete employment documentation",
            "owner": "HR",
            "due_date": "2027-01-05",
            "required": True,
        },
        {
            "task_id": "IT-001",
            "title": "Provision development laptop",
            "owner": "IT",
            "due_date": "2027-01-05",
            "required": True,
        },
        {
            "task_id": "TEAM-001",
            "title": "Schedule team introduction",
            "owner": "Team Lead",
            "due_date": "2027-01-07",
            "required": False,
        },
    ]


def test_generate_employee_onboarding_plan_creates_initial_plan():
    result = hr.generate_employee_onboarding_plan(
        valid_onboarding_employee(),
        valid_onboarding_tasks(),
    )

    assert result["employee"]["employee_id"] == "EMP-001"
    assert result["summary"] == {
        "total_tasks": 3,
        "completed_tasks": 0,
        "outstanding_tasks": 3,
        "required_tasks": 2,
        "required_tasks_completed": 0,
        "overall_status": "not_started",
    }
    assert result["outstanding_task_ids"] == [
        "HR-001",
        "IT-001",
        "TEAM-001",
    ]
    assert all(
        task["status"] == "outstanding"
        for task in result["tasks"]
    )
    assert result["human_review_required"] is True


def test_generate_employee_onboarding_plan_tracks_partial_completion():
    result = hr.generate_employee_onboarding_plan(
        valid_onboarding_employee(),
        valid_onboarding_tasks(),
        completed_task_ids=["HR-001"],
    )

    assert result["summary"]["overall_status"] == "in_progress"
    assert result["summary"]["completed_tasks"] == 1
    assert result["summary"]["required_tasks_completed"] == 1
    assert result["outstanding_task_ids"] == [
        "IT-001",
        "TEAM-001",
    ]
    assert result["tasks"][0]["status"] == "completed"
    assert result["tasks"][1]["status"] == "outstanding"


def test_generate_employee_onboarding_plan_completes_all_tasks():
    result = hr.generate_employee_onboarding_plan(
        valid_onboarding_employee(),
        valid_onboarding_tasks(),
        completed_task_ids=[
            "HR-001",
            "IT-001",
            "TEAM-001",
        ],
    )

    assert result["summary"]["overall_status"] == "completed"
    assert result["summary"]["completed_tasks"] == 3
    assert result["summary"]["outstanding_tasks"] == 0
    assert result["summary"]["required_tasks_completed"] == 2
    assert result["outstanding_task_ids"] == []


def test_generate_employee_onboarding_plan_preserves_task_owners_and_dates():
    result = hr.generate_employee_onboarding_plan(
        valid_onboarding_employee(),
        valid_onboarding_tasks(),
    )

    assert result["tasks"][0]["owner"] == "HR"
    assert result["tasks"][0]["due_date"] == "2027-01-05"
    assert result["tasks"][1]["owner"] == "IT"
    assert result["tasks"][2]["required"] is False


@pytest.mark.parametrize(
    "employee",
    [
        None,
        {},
        {
            "employee_id": "EMP-001",
            "employee_name": "Jordan Smith",
            "role": "Developer",
        },
        {
            "employee_id": "",
            "employee_name": "Jordan Smith",
            "role": "Developer",
            "start_date": "2027-01-05",
        },
        {
            "employee_id": "EMP-001",
            "employee_name": "Jordan Smith",
            "role": "Developer",
            "start_date": "05-01-2027",
        },
    ],
)
def test_generate_employee_onboarding_plan_rejects_invalid_employee(employee):
    with pytest.raises(hr.EmployeeOnboardingError):
        hr.generate_employee_onboarding_plan(
            employee,
            valid_onboarding_tasks(),
        )


@pytest.mark.parametrize(
    "tasks",
    [
        None,
        [],
        [{}],
        [
            {
                "task_id": "HR-001",
                "title": "Documentation",
                "owner": "HR",
                "due_date": "2027-01-05",
            }
        ],
        [
            {
                "task_id": "HR-001",
                "title": "Documentation",
                "owner": "HR",
                "due_date": "2027-01-05",
                "required": "yes",
            }
        ],
        [
            {
                "task_id": "HR-001",
                "title": "Documentation",
                "owner": "HR",
                "due_date": "invalid",
                "required": True,
            }
        ],
        [
            {
                "task_id": "HR-001",
                "title": "Documentation",
                "owner": "HR",
                "due_date": "2027-01-05",
                "required": True,
            },
            {
                "task_id": "HR-001",
                "title": "Duplicate",
                "owner": "IT",
                "due_date": "2027-01-05",
                "required": True,
            },
        ],
    ],
)
def test_generate_employee_onboarding_plan_rejects_invalid_tasks(tasks):
    with pytest.raises(hr.EmployeeOnboardingError):
        hr.generate_employee_onboarding_plan(
            valid_onboarding_employee(),
            tasks,
        )


@pytest.mark.parametrize(
    "completed_task_ids",
    [
        "HR-001",
        ["UNKNOWN"],
        ["HR-001", "HR-001"],
        [""],
        [None],
    ],
)
def test_generate_employee_onboarding_plan_rejects_invalid_completion_updates(
    completed_task_ids,
):
    with pytest.raises(hr.EmployeeOnboardingError):
        hr.generate_employee_onboarding_plan(
            valid_onboarding_employee(),
            valid_onboarding_tasks(),
            completed_task_ids=completed_task_ids,
        )
