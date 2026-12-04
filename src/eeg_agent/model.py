"""OpenAI-compatible DeepSeek Function Calling and EEG workflow orchestration."""

import json
import os
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from dotenv import dotenv_values

from .engine import encode
from .science import TOOLS, EEGError
from .workflow import check_plan, execute_recipe, verify_completion

PROVIDERS = {
    "deepseek": (
        "https://api.deepseek.com",
        "deepseek-flash",
        ("DEEPSEEK_API_KEY", "author_api_key"),
    ),
    "qianfan": (
        "https://qianfan.baidubce.com/v2",
        "deepseek-v4.1-flash",
        ("QIANFAN_API_KEY", "baidu_api_key"),
    ),
    "qianfan-token-plan": (
        "https://qianfan.baidubce.com/v2/tokenplan/personal",
        "deepseek-v4.1-flash",
        ("QIANFAN_API_KEY", "baidu_api_key"),
    ),
}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Chat:
    def __init__(self, options, env_file=None, transport=None):
        provider = options.get("provider", "deepseek")
        self.custom = provider == "custom"
        if self.custom:
            if transport is None or not options.get("model"):
                raise EEGError(
                    "invalid_model", "A custom browser connection requires a model ID"
                )
            self.model = options["model"]
            self.transport = transport
            return
        default_url, default_model, key_names = PROVIDERS[provider]
        env = dotenv_values(env_file, interpolate=False) if env_file else {}
        explicit_key = options.get("key_var")
        self.key = next(
            (
                os.environ.get(name) or env.get(name)
                for name in ((explicit_key,) if explicit_key else key_names)
                if os.environ.get(name) or env.get(name)
            ),
            None,
        )
        if not self.key and transport is None:
            raise EEGError(
                "missing_key",
                f"Set {explicit_key or key_names[0]} or select an env file",
            )
        base_url = options.get("base_url") or default_url
        parts = urlsplit(base_url)
        if (
            parts.scheme != "https"
            or not parts.hostname
            or parts.username
            or parts.password
            or parts.query
            or parts.fragment
        ):
            raise EEGError(
                "invalid_endpoint",
                "Model base URL must be HTTPS without embedded credentials",
            )
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = options.get("model") or default_model
        self.transport = transport or self._post

    def _post(self, payload):
        request = Request(
            self.url,
            data=encode(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.key}",
                "Content-Type": "application/json",
            },
        )
        with build_opener(NoRedirect).open(request, timeout=25) as response:
            return json.load(response)

    def complete(self, messages, tools, run):
        payload = {
            "model": self.model,
            "messages": messages,
        }
        if not self.custom:
            payload.update(
                temperature=0, max_tokens=2600, thinking={"type": "disabled"}
            )
        if tools:
            payload.update(tools=tools, tool_choice="auto")
        else:
            payload["response_format"] = {"type": "json_object"}
        failure = "Model endpoint could not be reached"
        for attempt in range(3):
            run.event("model_request", model=self.model, attempt=attempt + 1)
            try:
                result = self.transport(payload)
                reply = result["choices"][0]["message"]
                message = {"role": "assistant", "content": reply.get("content")}
                if reply.get("tool_calls"):
                    message["tool_calls"] = [
                        {
                            "id": item["id"],
                            "type": "function",
                            "function": item["function"],
                        }
                        for item in reply["tool_calls"]
                    ]
                usage = {
                    k: result.get("usage", {}).get(k, 0) or 0
                    for k in (
                        "prompt_tokens",
                        "completion_tokens",
                        "prompt_cache_hit_tokens",
                        "prompt_cache_miss_tokens",
                    )
                }
                if not usage["prompt_cache_hit_tokens"]:
                    usage["prompt_cache_hit_tokens"] = (
                        result.get("usage", {}).get("prompt_tokens_details") or {}
                    ).get("cached_tokens", 0) or 0
                if not usage["prompt_cache_miss_tokens"]:
                    usage["prompt_cache_miss_tokens"] = max(
                        0, usage["prompt_tokens"] - usage["prompt_cache_hit_tokens"]
                    )
                run.event(
                    "model_response",
                    model=self.model,
                    served_model=result.get("model"),
                    usage=usage,
                )
                return message
            except HTTPError as exc:
                failure = f"Model service returned HTTP {exc.code}"
                run.event("model_error", status=exc.code, attempt=attempt + 1)
                if exc.code not in {408, 429, 500, 502, 503, 504}:
                    break
            except (URLError, TimeoutError, OSError) as exc:
                run.event(
                    "model_error", error_type=type(exc).__name__, attempt=attempt + 1
                )
            except (ValueError, TypeError, KeyError, IndexError):
                failure = "Model service returned an invalid completion payload"
                break
            if attempt < 2:
                sleep(0.5 * 2**attempt)
        raise EEGError("model_unavailable", failure)


def schemas():
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": cls.model_json_schema(),
            },
        }
        for name, (cls, _, _, _, description) in TOOLS.items()
    ]


def agent_messages(run, *, plan=False):
    from .knowledge import context

    instruction = run.config["instruction"]
    knowledge = context(instruction, run.config.get("knowledge", "off"))
    contract = (
        "You operate a local EEG analysis workflow with one user-selected recording. Respect requested "
        "processing, units, channels, and outputs. Inspect the sampling rate before making frequency choices. "
        "Never substitute another operation for an explicitly requested one. Do not invent artifact IDs. "
        "Use the scientific tools to produce files and stop when the request is satisfied. "
        "If impossible, explain what prevents completion and state the tool error code. "
        "Finish with JSON containing status (success, failed or clarification), summary, and error_code if applicable."
    )
    if plan:
        contract += (
            " Return only a JSON object with a steps array and no tool calls. Each step has keys id, tool, arguments. "
            "Set arguments.source to @ followed by the ID of an earlier step. These are the available tools: "
            + encode(schemas())
        )
    if knowledge:
        contract += " Planning references: " + encode(knowledge)
    return [
        {"role": "system", "content": contract},
        {
            "role": "user",
            "content": encode(
                {
                    "request": instruction,
                    "constraints": run.config.get("constraints", {}),
                }
            ),
        },
    ]


def _reply_data(reply):
    content = reply.get("content") or ""
    try:
        message = json.loads(
            content.removeprefix("```json").removesuffix("```").strip()
        )
        if isinstance(message, dict):
            return message
    except ValueError:
        pass
    return {"status": "failed", "summary": content}


def run_agent(run, chat):
    strategy = run.config["strategy"]
    enabled = strategy == "verified"
    validate = enabled and run.config.get("validate", True)
    restore = enabled and run.config.get("recover", True)
    replan = enabled and run.config.get("replan", True)
    if strategy == "plan":
        plan = run.get("plan")
        if plan is None:
            result = _reply_data(chat.complete(agent_messages(run, plan=True), [], run))
            plan = check_plan(result.get("steps"))
            run.set("plan", plan)
        return execute_recipe(run, plan, validate=False, recover=False, retries=0)
    if run.get("agent_started") and not restore:
        raise EEGError(
            "checkpoint_disabled",
            "This strategy cannot restore an interrupted agent session",
        )
    run.set("agent_started", True)
    messages = run.get("dialogue") or agent_messages(run)
    failures = [item for item in run.events() if item["event"] == "error"]
    for _ in range(run.config.get("max_turns", 22)):
        last_assistant = next(
            (item for item in reversed(messages) if item["role"] == "assistant"), None
        )
        seen = set()
        for item in reversed(messages):
            if item["role"] != "tool":
                break
            seen.add(item["tool_call_id"])
        pending = [
            item
            for item in (last_assistant or {}).get("tool_calls", [])
            if item["id"] not in seen
        ]
        if not pending:
            if sum(
                item["event"] == "model_request" and item["attempt"] == 1
                for item in run.events()
            ) >= run.config.get("max_turns", 22):
                break
            reply = chat.complete(messages, schemas(), run)
            messages.append(reply)
            run.set("dialogue", messages)
            pending = reply.get("tool_calls", [])
            if not pending:
                result = _reply_data(reply)
                state = result.get("status", "failed")
                produced = [
                    key
                    for item in messages
                    if item["role"] == "tool"
                    for key in json.loads(item["content"]).get("artifact_ids", [])
                ]
                if state == "success" and validate:
                    try:
                        verify_completion(run, produced)
                    except EEGError as exc:
                        if replan:
                            messages.append(
                                {
                                    "role": "user",
                                    "content": encode({"executor_feedback": exc.info}),
                                }
                            )
                            run.set("dialogue", messages)
                            continue
                        return run.finish("failed", exc.info, produced)
                error = None
                if state != "success":
                    code = result.get("error_code")
                    error = next(
                        (
                            item["error"]
                            for item in reversed(failures)
                            if item["error"]["code"] == code
                        ),
                        None,
                    )
                    error = error or {
                        "code": "incomplete",
                        "message": result.get(
                            "summary", "Agent reported an incomplete task"
                        ),
                    }
                return run.finish(
                    state if state in {"success", "clarification"} else "failed",
                    error,
                    produced,
                )
        if len(pending) > 12:
            raise EEGError("tool_budget", "Too many tool calls in one model turn")
        for item in pending:
            action = item["function"]
            try:
                args = json.loads(
                    action["arguments"], parse_constant=lambda value: None
                )
            except (TypeError, ValueError):
                args = None
            response = run.call(
                action["name"], args, validate=validate, recover=restore
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": item["id"],
                    "content": encode(response),
                }
            )
            run.set("dialogue", messages)
            if response["status"] == "error":
                failures.append({"error": response["error"]})
                if enabled and not replan:
                    return run.finish("failed", response["error"])
    raise EEGError("model_budget", "Model reached the configured turn budget")
