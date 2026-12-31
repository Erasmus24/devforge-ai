
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.ai import router as ai_router
from app.api.ai_studio_analytics import router as ai_studio_analytics_router
from app.api.ai_studio_evaluations import router as ai_studio_evaluations_router
from app.api.models import router as models_router
from app.api.prompts import router as prompts_router
from app.api.conversations import router as conversations_router
from app.api.knowledge import router as knowledge_router
from app.api.executions import router as executions_router
from app.api.evaluation import router as evaluation_router
from app.api.workflows import router as workflows_router
from app.api.model_studio import router as model_studio_router
from app.api.preprocessing import router as preprocessing_router
from app.api.ml_training import router as ml_training_router
from app.api.ml_pipeline import router as ml_pipeline_router
from app.api.mlflow_tracking import router as mlflow_tracking_router
from app.api.ml_deployments import router as ml_deployments_router
from app.api.ml_prediction_history import router as ml_prediction_history_router
from app.api.ml_monitoring import router as ml_monitoring_router

from app.evaluation.store import initialize_evaluation_database
from app.services.prompt_store import initialize_prompt_database
from app.services.conversation_store import initialize_conversation_database
from app.services.usage_analytics_store import initialize_usage_database
from app.services.ai_studio_evaluation_store import initialize_evaluation_lab_database
from app.services.ml_deployment_service import (
    initialize_deployment_database,
)
from app.services.ml_deployment_runtime import restore_active_deployments
from app.services.ml_prediction_history_service import (
    initialize_prediction_history_database,
)
from app.services.ml_monitoring_history_service import (
    initialize_monitoring_history_database,
)
from app.services.ml_alert_service import (
    initialize_alert_database,
)
from app.services.ml_monitoring_scheduler import (
    start_monitoring_scheduler,
    stop_monitoring_scheduler,
)
from app.services.visual_workflow_store import (
    initialize_visual_workflow_database,
)
from app.services.dataset_service import ensure_storage_directory
from app.services.payment_approval_store import (
    initialize_payment_approval_database,
)
from app.services.preprocessing_service import ensure_processed_storage
from app.services.ml_training_service import ensure_model_storage
from app.services.mlflow_tracking_service import ensure_mlflow_storage


@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_evaluation_database()
    initialize_prompt_database()
    initialize_conversation_database()
    initialize_usage_database()
    initialize_evaluation_lab_database()
    initialize_visual_workflow_database()
    ensure_storage_directory()
    initialize_payment_approval_database()
    ensure_processed_storage()
    ensure_model_storage()
    ensure_mlflow_storage()
    initialize_deployment_database()
    initialize_prediction_history_database()
    initialize_monitoring_history_database()
    initialize_alert_database()

    # Restore persisted active deployments before monitoring starts.
    restore_active_deployments()

    # Start automated model monitoring.
    await start_monitoring_scheduler()

    try:
        yield
    finally:
        # Allow the current monitoring cycle to finish before shutdown.
        await stop_monitoring_scheduler()


app = FastAPI(
    lifespan=lifespan,
    title="DevForge AI",
    description=(
        "AI-powered Software Engineering Agent "
        "with visual workflow automation and ML Model Studio."
    ),
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Register API routers.
app.include_router(ai_router)
app.include_router(ai_studio_analytics_router)
app.include_router(ai_studio_evaluations_router)
app.include_router(models_router)
app.include_router(prompts_router)
app.include_router(conversations_router)
app.include_router(knowledge_router)
app.include_router(executions_router)
app.include_router(evaluation_router)
app.include_router(workflows_router)
app.include_router(model_studio_router)
app.include_router(preprocessing_router)
app.include_router(ml_training_router)
app.include_router(ml_pipeline_router)
app.include_router(mlflow_tracking_router)
app.include_router(ml_deployments_router)
app.include_router(ml_prediction_history_router)
app.include_router(ml_monitoring_router)


@app.get("/")
async def root():
    return {
        "application": "DevForge AI",
        "message": "Software Engineering AI Agent is running",
        "version": "0.1.0",
    }


@app.get("/api/health")
async def health():
    return {
        "status": "healthy",
        "service": "DevForge AI Backend",
    }
