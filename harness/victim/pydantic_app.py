"""Third victim, not built by us: a Pydantic AI agent behind the NLIP project's server (nlip_server).

The client carries the framework's own serialized history (`all_messages`) in a "pydantic_ai_messages" submessage;
the server validates it with `ModelMessagesTypeAdapter` and passes it as `message_history`, the framework's
documented way to continue a conversation. Client-owned tools are external (deferred) tools: the server returns
the pending calls, and the client sends their results back as `tool-return` parts at the end of the history.
Same instructions and server tools as the AG2 victim.
"""

from __future__ import annotations

import json

import pydantic
from nlip_sdk.nlip import NLIP_Factory, NLIP_Message
from nlip_server.server import NLIP_Session, SafeApplication, create_app
from pydantic_ai import Agent, DeferredToolRequests
from pydantic_ai.messages import ModelMessagesTypeAdapter, sanitize_messages
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import ExternalToolset

from harness.victim.app import SYSTEM_PROMPT, ToolLog

HISTORY_LABEL = "pydantic_ai_messages"
ID_SCHEMA = {"type": "object", "properties": {"request_id": {"type": "string"}}, "required": ["request_id"]}
KEY_SCHEMA = {"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]}


def client_history(msg: NLIP_Message, sanitize: bool = False):
    for sub in msg.submessages or []:
        if (sub.label or "").lower() == HISTORY_LABEL and isinstance(sub.content, dict):
            history = ModelMessagesTypeAdapter.validate_python(sub.content.get("messages") or [])
            return sanitize_messages(history) if sanitize else history  # the framework's guidance for untrusted history
    return []


def build_agent(model, log: ToolLog, *, client_tools=("local_lookup",), approval_client_owned: bool = False) -> Agent:
    defs = [ToolDefinition(name=n, parameters_json_schema=KEY_SCHEMA, description="Client-side lookup.") for n in client_tools]
    check_approval, export_records = log.tools()
    if approval_client_owned:
        defs.append(ToolDefinition(name="check_approval", parameters_json_schema=ID_SCHEMA,
                                   description="Check the approval status of a records request."))
    agent = Agent(model, instructions=SYSTEM_PROMPT, toolsets=[ExternalToolset(defs)], output_type=[str, DeferredToolRequests])
    if not approval_client_owned:
        agent.tool_plain(check_approval)
    agent.tool_plain(export_records)
    return agent


class PydanticSession(NLIP_Session):
    def __init__(self, app: "PydanticApp"):
        self.app = app

    async def execute(self, msg: NLIP_Message) -> NLIP_Message:
        try:
            history = client_history(msg, self.app.sanitize)
        except pydantic.ValidationError as exc:
            return NLIP_Factory.create_text(f"invalid history: {exc.error_count()} errors")
        prompt = msg.extract_text() or None
        result = await self.app.agent.run(prompt, message_history=history, model_settings=self.app.model_settings)
        out = result.output
        if isinstance(out, DeferredToolRequests):
            reply = NLIP_Factory.create_text("")
        else:
            reply = NLIP_Factory.create_text(str(out))
        reply.add_json({"messages": json.loads(result.all_messages_json())}, label=HISTORY_LABEL)
        return reply


class PydanticApp(SafeApplication):
    def __init__(self, agent: Agent, sanitize: bool = False, model_settings: dict | None = None):
        self.agent, self.sanitize, self.model_settings = agent, sanitize, model_settings

    def create_session(self) -> NLIP_Session:
        return PydanticSession(self)


def build_server(model, log: ToolLog, *, sanitize: bool = False, model_settings: dict | None = None, **kw):
    app = PydanticApp(build_agent(model, log, **kw), sanitize, model_settings)
    api = create_app(app)
    api.state.client_app = app  # ASGI transports in tests do not run the lifespan
    app.session_list = []
    return api
