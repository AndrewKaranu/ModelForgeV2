"""FastAPI routes for Milestone 5 Agent Studio, Local Agent Bus, and MCP/Secret management."""

from __future__ import annotations

import json
import logging
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.routing import APIRoute
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from .agent_bus import (
    AgentBackendId,
    AgentBusError,
    AgentDiscoveryResponse,
    AgentRole,
    AgentSecretStore,
    PermissionDecision,
    ProviderSecretStatus,
    SecretProvider,
    discover_agent_backends,
)
from .agent_orchestrator import AgentOrchestrator
from .agent_store import AgentPermissionRequest, AgentSession, AgentTurn
from .dataset_contracts import NonBlank, _Contract

_LOGGER = logging.getLogger(__name__)


class AgentApiError(_Contract):
    code: NonBlank
    message: NonBlank


class CreateAgentSessionRequest(_Contract):
    goal: NonBlank
    backend_id: AgentBackendId = "local_deterministic"
    title: str | None = None
    dataset_id: str | None = None
    version_id: str | None = None
    experiment_revision_id: str | None = None


class AgentSessionListResponse(_Contract):
    sessions: tuple[AgentSession, ...]


class RunAgentTurnRequest(_Contract):
    role: AgentRole
    prompt: str | None = None
    experiment_revision_id: str | None = None
    job_type: NonBlank = "scripted_train"
    raw_receipts: dict[str, Any] | None = None
    claimed_metrics: dict[str, float] | None = None


class ResolvePermissionRequest(_Contract):
    decision: PermissionDecision
    edited_source_code: str | None = None
    note: str | None = None


class SetSecretRequest(_Contract):
    provider: SecretProvider
    api_key: NonBlank


class SecretListResponse(_Contract):
    secrets: tuple[ProviderSecretStatus, ...]


class _AgentRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def typed_handler(request: Request):
            try:
                return await handler(request)
            except ValueError as exc:
                return JSONResponse(
                    AgentApiError(code="invalid_request", message=str(exc)).model_dump(mode="json"),
                    status_code=422,
                )
            except AgentBusError as exc:
                return JSONResponse(
                    AgentApiError(code=exc.code, message=exc.message).model_dump(mode="json"),
                    status_code=503,
                )
            except (OSError, ValidationError) as exc:
                _LOGGER.warning("Agent Studio storage error (%s)", type(exc).__name__)
                return JSONResponse(
                    AgentApiError(code="agent_storage_error", message="Agent storage could not be accessed.").model_dump(mode="json"),
                    status_code=503,
                )

        return typed_handler


def _orchestrator(request: Request) -> AgentOrchestrator:
    return request.app.state.agent_orchestrator


def _secret_store(request: Request) -> AgentSecretStore:
    return request.app.state.agent_secrets


Orchestrator = Annotated[AgentOrchestrator, Depends(_orchestrator)]
Secrets = Annotated[AgentSecretStore, Depends(_secret_store)]

agent_router = APIRouter(route_class=_AgentRoute, tags=["agents"])


@agent_router.get("/api/agents/backends", operation_id="discoverAgentBackends")
async def get_agent_backends(orchestrator: Orchestrator, secrets: Secrets) -> AgentDiscoveryResponse:
    data_dir = orchestrator.data_dir or orchestrator.store.data_dir
    return await run_in_threadpool(discover_agent_backends, data_dir, secrets)


@agent_router.get("/api/agents/secrets", operation_id="listAgentSecrets")
async def list_agent_secrets(secrets: Secrets) -> SecretListResponse:
    return SecretListResponse(secrets=await run_in_threadpool(secrets.list_statuses))


@agent_router.put("/api/agents/secrets", operation_id="setAgentSecret")
async def set_agent_secret(body: SetSecretRequest, secrets: Secrets) -> ProviderSecretStatus:
    return await run_in_threadpool(secrets.set_key, body.provider, body.api_key)


@agent_router.delete("/api/agents/secrets/{provider}", operation_id="deleteAgentSecret")
async def delete_agent_secret(provider: SecretProvider, secrets: Secrets) -> ProviderSecretStatus:
    return await run_in_threadpool(secrets.delete_key, provider)


@agent_router.get("/api/agents/sessions", operation_id="listAgentSessions")
async def list_agent_sessions(orchestrator: Orchestrator) -> AgentSessionListResponse:
    return AgentSessionListResponse(sessions=await run_in_threadpool(orchestrator.store.list_sessions))


@agent_router.post("/api/agents/sessions", status_code=201, operation_id="createAgentSession")
async def create_agent_session(body: CreateAgentSessionRequest, orchestrator: Orchestrator) -> AgentSession:
    return await run_in_threadpool(
        orchestrator.create_session,
        goal=body.goal,
        backend_id=body.backend_id,
        title=body.title,
        dataset_id=body.dataset_id,
        version_id=body.version_id,
        experiment_revision_id=body.experiment_revision_id,
    )


@agent_router.get("/api/agents/sessions/{session_id}", operation_id="getAgentSession")
async def get_agent_session(session_id: str, orchestrator: Orchestrator) -> AgentSession:
    session = await run_in_threadpool(orchestrator.store.get_session, session_id)
    if session is None:
        raise ValueError("This Agent Studio session was not found.")
    return session


@agent_router.post("/api/agents/sessions/{session_id}/turns", status_code=201, operation_id="runAgentTurn")
async def run_agent_turn(session_id: str, body: RunAgentTurnRequest, orchestrator: Orchestrator) -> AgentTurn:
    return await run_in_threadpool(
        orchestrator.run_turn,
        session_id,
        role=body.role,
        prompt=body.prompt,
        experiment_revision_id=body.experiment_revision_id,
        raw_receipts=body.raw_receipts,
        claimed_metrics=body.claimed_metrics,
        job_type=body.job_type,
    )


@agent_router.post(
    "/api/agents/sessions/{session_id}/permissions/{permission_id}",
    operation_id="resolveAgentPermission",
)
async def resolve_agent_permission(
    session_id: str,
    permission_id: str,
    body: ResolvePermissionRequest,
    orchestrator: Orchestrator,
) -> AgentPermissionRequest:
    return await run_in_threadpool(
        orchestrator.resolve_permission,
        session_id,
        permission_id,
        decision=body.decision,
        edited_source_code=body.edited_source_code,
        note=body.note,
    )


@agent_router.get("/api/agents/sessions/{session_id}/events", operation_id="streamAgentSessionEvents")
async def stream_agent_session_events(session_id: str, orchestrator: Orchestrator) -> StreamingResponse:
    session = await run_in_threadpool(orchestrator.store.get_session, session_id)
    if session is None:
        raise ValueError("This Agent Studio session was not found.")

    def _event_stream():
        yield f"event: session\ndata: {json.dumps({'session_id': session.session_id, 'active_role': session.active_role, 'promotion_blocked': session.promotion_blocked})}\n\n"
        for turn in session.turns:
            yield f"event: turn\ndata: {turn.model_dump_json()}\n\n"
        for perm in session.permissions:
            yield f"event: permission\ndata: {perm.model_dump_json()}\n\n"
        for verdict in session.verdicts:
            yield f"event: verdict\ndata: {verdict.model_dump_json()}\n\n"

    return StreamingResponse(_event_stream(), media_type="text/event-stream")
