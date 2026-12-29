import json
import sqlite3

import app.services.visual_workflow_store as store


def configure_test_database(monkeypatch, database_path):
    def get_connection():
        connection = sqlite3.connect(database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        return connection

    monkeypatch.setattr(store, "get_database_connection", get_connection)


def create_legacy_database(database_path):
    connection = sqlite3.connect(database_path)

    try:
        connection.executescript("""
            CREATE TABLE visual_workflows (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                nodes_json TEXT NOT NULL,
                edges_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE visual_workflow_runs (
                id TEXT PRIMARY KEY,
                workflow_id TEXT NOT NULL,
                status TEXT NOT NULL,
                input_text TEXT NOT NULL,
                output_text TEXT DEFAULT '',
                node_results_json TEXT NOT NULL,
                error TEXT,
                duration_seconds REAL DEFAULT 0,
                started_at TEXT NOT NULL,
                completed_at TEXT,
                FOREIGN KEY (workflow_id)
                    REFERENCES visual_workflows(id)
                    ON DELETE CASCADE
            );

            INSERT INTO visual_workflows (
                id, name, nodes_json, edges_json, created_at, updated_at
            ) VALUES (
                'legacy-workflow',
                'Legacy workflow',
                '[]',
                '[]',
                '2026-01-01T00:00:00+00:00',
                '2026-01-01T00:00:00+00:00'
            );

            INSERT INTO visual_workflow_runs (
                id, workflow_id, status, input_text, output_text,
                node_results_json, error, duration_seconds,
                started_at, completed_at
            ) VALUES (
                'legacy-run',
                'legacy-workflow',
                'completed',
                'Original input',
                'Original output',
                '[]',
                NULL,
                0.1,
                '2026-01-01T00:00:00+00:00',
                '2026-01-01T00:00:01+00:00'
            );
        """)
        connection.commit()
    finally:
        connection.close()


def test_initialize_creates_structured_workflow_run_columns(
    tmp_path,
    monkeypatch,
):
    database_path = tmp_path / "workflow-store.db"
    configure_test_database(monkeypatch, database_path)

    store.initialize_visual_workflow_database()

    connection = sqlite3.connect(database_path)
    try:
        columns = {
            row[1]
            for row in connection.execute(
                "PRAGMA table_info(visual_workflow_runs)"
            ).fetchall()
        }
    finally:
        connection.close()

    assert {
        "input_data_json",
        "has_input_data",
        "output_data_json",
        "has_output_data",
    }.issubset(columns)


def test_initialize_migrates_legacy_runs_without_losing_history(
    tmp_path,
    monkeypatch,
):
    database_path = tmp_path / "legacy-workflow-store.db"
    create_legacy_database(database_path)
    configure_test_database(monkeypatch, database_path)

    store.initialize_visual_workflow_database()

    runs = store.get_visual_workflow_runs("legacy-workflow")

    assert len(runs) == 1
    assert runs[0]["execution_id"] == "legacy-run"
    assert runs[0]["input"] == "Original input"
    assert runs[0]["output"] == "Original output"
    assert runs[0]["node_results"] == []
    assert runs[0]["has_input_data"] is False
    assert runs[0]["input_data"] is None
    assert runs[0]["has_output_data"] is False
    assert runs[0]["output_data"] is None


def test_workflow_run_preserves_structured_json_and_explicit_null(
    tmp_path,
    monkeypatch,
):
    database_path = tmp_path / "structured-workflow-store.db"
    configure_test_database(monkeypatch, database_path)

    store.initialize_visual_workflow_database()

    workflow = store.create_visual_workflow(
        name="Structured workflow",
        nodes=[],
        edges=[],
    )

    input_data = None
    output_data = {
        "customer": {"id": 42, "name": "Ada"},
        "active": True,
        "tags": ["priority", "new"],
    }

    execution_id = store.save_visual_workflow_run(
        workflow_id=workflow["workflow_id"],
        status="completed",
        input_text="",
        output_text="Processed customer",
        node_results=[
            {
                "node_id": "trigger-1",
                "node_type": "trigger",
                "status": "completed",
                "output": "",
                "output_data": None,
                "has_output_data": True,
            }
        ],
        error=None,
        duration_seconds=0.2,
        started_at="2026-01-01T00:00:00+00:00",
        completed_at="2026-01-01T00:00:01+00:00",
        input_data=input_data,
        has_input_data=True,
        output_data=output_data,
        has_output_data=True,
    )

    runs = store.get_visual_workflow_runs(workflow["workflow_id"])

    assert len(runs) == 1
    assert runs[0]["execution_id"] == execution_id
    assert runs[0]["has_input_data"] is True
    assert runs[0]["input_data"] is None
    assert runs[0]["has_output_data"] is True
    assert runs[0]["output_data"] == output_data
    assert runs[0]["node_results"][0]["has_output_data"] is True
    assert runs[0]["node_results"][0]["output_data"] is None


def test_workflow_run_without_structured_data_keeps_absence_flags_false(
    tmp_path,
    monkeypatch,
):
    database_path = tmp_path / "text-workflow-store.db"
    configure_test_database(monkeypatch, database_path)

    store.initialize_visual_workflow_database()

    workflow = store.create_visual_workflow(
        name="Text workflow",
        nodes=[],
        edges=[],
    )

    store.save_visual_workflow_run(
        workflow_id=workflow["workflow_id"],
        status="completed",
        input_text="Hello",
        output_text="World",
        node_results=[],
        error=None,
        duration_seconds=0.1,
        started_at="2026-01-01T00:00:00+00:00",
        completed_at="2026-01-01T00:00:01+00:00",
    )

    runs = store.get_visual_workflow_runs(workflow["workflow_id"])

    assert runs[0]["input"] == "Hello"
    assert runs[0]["output"] == "World"
    assert runs[0]["has_input_data"] is False
    assert runs[0]["has_output_data"] is False
    assert runs[0]["input_data"] is None
    assert runs[0]["output_data"] is None
