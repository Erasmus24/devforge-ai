from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.ai import router as ai_router

app = FastAPI(
    title="DevForge AI",
    description="AI-powered Software Engineering Agent",
    version="0.1.0"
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

app.include_router(ai_router)

@app.get("/")
async def root():
    return {
        "application": "DevForge AI",
        "message": "Software Engineering AI Agent is running",
        "version": "0.1.0"
    }

@app.get("/api/health")
async def health():
    return {
        "status": "healthy",
        "service": "DevForge AI Backend"
    }
