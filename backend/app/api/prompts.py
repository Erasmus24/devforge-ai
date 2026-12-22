import logging
import re

from typing import Any

from fastapi import APIRouter, HTTPException, Query, status
from pydantic import BaseModel, Field, field_validator, model_validator

from app.services.prompt_store import (
    create_prompt,
    get_prompt,
    list_prompts,
    update_prompt,
    delete_prompt,
)


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/prompts",
    tags=["Prompt Management"],
)


class PromptVariable(BaseModel):
    name: str = Field(
        min_length=1,
        max_length=100,
        pattern=r"^[a-zA-Z_][a-zA-Z0-9_]*$",
    )
    description: str = Field(default="", max_length=500)
    default_value: str | None = Field(default=None, max_length=4000)
    required: bool = True


class PromptRequest(BaseModel):
    name: str = Field(min_length=1, max_length=150)
    description: str = Field(default="", max_length=1000)
    category: str = Field(default="general", min_length=1, max_length=50)
    system_instruction: str | None = Field(default=None, max_length=4000)
    template: str = Field(min_length=1, max_length=12000)
    variables: list[PromptVariable] = Field(default_factory=list, max_length=50)

    @field_validator("name", "category")
    @classmethod
    def normalize_text(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("This field cannot be empty.")

        return value

    @field_validator("description", "template")
    @classmethod
    def trim_text(cls, value: str) -> str:
        return value.strip()

    @model_validator(mode="after")
    def validate_template_variables(self):
        placeholders = set(
            re.findall(
                r"\{\{\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\}\}",
                self.template,
            )
        )

        variable_names = [variable.name for variable in self.variables]

        if len(variable_names) != len(set(variable_names)):
            raise ValueError("Variable names must be unique.")

        defined_variables = set(variable_names)

        missing = placeholders - defined_variables
        unused = defined_variables - placeholders

        if missing:
            raise ValueError(
                f"Missing variable definitions: {', '.join(sorted(missing))}"
            )

        if unused:
            raise ValueError(
                f"Unused variable definitions: {', '.join(sorted(unused))}"
            )

        return self


class PromptResponse(BaseModel):
    id: str
    name: str
    description: str
    category: str
    system_instruction: str | None
    template: str
    variables: list[dict[str, Any]]
    created_at: str
    updated_at: str


class PromptListResponse(BaseModel):
    prompts: list[PromptResponse]
    total: int
    limit: int
    offset: int


class PromptDeleteResponse(BaseModel):
    prompt_id: str
    status: str


@router.post(
    "",
    response_model=PromptResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_prompt_endpoint(request: PromptRequest):
    """Create a prompt in the persistent prompt library."""

    try:
        result = create_prompt(
            name=request.name,
            description=request.description,
            category=request.category.lower(),
            system_instruction=request.system_instruction,
            template=request.template,
            variables=[
                variable.model_dump()
                for variable in request.variables
            ],
        )

        return PromptResponse(**result)

    except Exception as error:
        logger.exception("Prompt creation failed")

        raise HTTPException(
            status_code=500,
            detail="Prompt could not be created.",
        ) from error


@router.get(
    "",
    response_model=PromptListResponse,
)
async def get_prompts(
    search: str = Query(default="", max_length=200),
    category: str | None = Query(default=None, max_length=50),
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    """Search and list saved prompts."""

    try:
        result = list_prompts(
            search=search.strip(),
            category=category.strip().lower() if category else None,
            limit=limit,
            offset=offset,
        )

        return PromptListResponse(**result)

    except Exception as error:
        logger.exception("Prompt listing failed")

        raise HTTPException(
            status_code=500,
            detail="Prompts could not be retrieved.",
        ) from error


@router.get(
    "/{prompt_id}",
    response_model=PromptResponse,
)
async def get_prompt_endpoint(prompt_id: str):
    """Retrieve one saved prompt."""

    try:
        result = get_prompt(prompt_id)

        if result is None:
            raise HTTPException(
                status_code=404,
                detail="Prompt not found.",
            )

        return PromptResponse(**result)

    except HTTPException:
        raise

    except Exception as error:
        logger.exception("Prompt retrieval failed")

        raise HTTPException(
            status_code=500,
            detail="Prompt could not be retrieved.",
        ) from error


@router.put(
    "/{prompt_id}",
    response_model=PromptResponse,
)
async def update_prompt_endpoint(
    prompt_id: str,
    request: PromptRequest,
):
    """Update an existing saved prompt."""

    try:
        result = update_prompt(
            prompt_id=prompt_id,
            name=request.name,
            description=request.description,
            category=request.category.lower(),
            system_instruction=request.system_instruction,
            template=request.template,
            variables=[
                variable.model_dump()
                for variable in request.variables
            ],
        )

        if result is None:
            raise HTTPException(
                status_code=404,
                detail="Prompt not found.",
            )

        return PromptResponse(**result)

    except HTTPException:
        raise

    except Exception as error:
        logger.exception("Prompt update failed")

        raise HTTPException(
            status_code=500,
            detail="Prompt could not be updated.",
        ) from error


@router.delete(
    "/{prompt_id}",
    response_model=PromptDeleteResponse,
)
async def delete_prompt_endpoint(prompt_id: str):
    """Delete a saved prompt."""

    try:
        deleted = delete_prompt(prompt_id)

        if not deleted:
            raise HTTPException(
                status_code=404,
                detail="Prompt not found.",
            )

        return PromptDeleteResponse(
            prompt_id=prompt_id,
            status="deleted",
        )

    except HTTPException:
        raise

    except Exception as error:
        logger.exception("Prompt deletion failed")

        raise HTTPException(
            status_code=500,
            detail="Prompt could not be deleted.",
        ) from error
