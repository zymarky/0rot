"""Hard Erase + Validated Scratchpad (HEVS) adapter.

Conversation history is never stored or re-injected. Durable memory lives in
SQLite. Optional JSON exports exist only for local inspection.
"""

from __future__ import annotations

import json
import os
import uuid
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple

from zerorot.jsonutil import compute_diff, first_immutable_violation, rejection_hint
from zerorot.models import (
    MutationResult,
    ZeroRotError,
    ceiling_exceeded_result,
    error_result,
    rejected_result,
    success_result,
)
from zerorot.store import ZeroRotStore
from zerorot.tokens import estimate_messages_tokens, estimate_text_tokens, payload_char_count


if TYPE_CHECKING:
    from langchain.tools import StructuredTool as _StructuredTool
else:
    # Keep get_type_hints usable without importing the optional LangChain extra.
    _StructuredTool = Any


Executor = Callable[[List[Dict[str, str]]], str]


class AssemblyReceipt:
    """Metadata about an assembled payload."""
    
    def __init__(
        self,
        message_count: int,
        token_estimate: int,
        scratchpad_bytes: int,
        scratchpad_tokens: int,
        ceiling_respected: bool,
        version: int,
    ):
        self.message_count = message_count
        self.token_estimate = token_estimate
        self.scratchpad_bytes = scratchpad_bytes
        self.scratchpad_tokens = scratchpad_tokens
        self.ceiling_respected = ceiling_respected
        self.version = version
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "message_count": self.message_count,
            "token_estimate": self.token_estimate,
            "scratchpad_bytes": self.scratchpad_bytes,
            "scratchpad_tokens": self.scratchpad_tokens,
            "ceiling_respected": self.ceiling_respected,
            "version": self.version,
        }
    
    def __repr__(self) -> str:
        return (
            f"AssemblyReceipt(messages={self.message_count}, "
            f"tokens={self.token_estimate}, "
            f"scratchpad_bytes={self.scratchpad_bytes}, "
            f"ceiling_ok={self.ceiling_respected})"
        )


def default_data_dir() -> str:
    return os.environ.get("ZEROROT_DATA_DIR", os.path.join(os.getcwd(), ".zerorot"))


class ZeroRotAdapter:
    """Universal middleware for O(1)-history agent loops."""

    def __init__(
        self,
        initial_state: Optional[Dict[str, Any]] = None,
        immutable_paths: Optional[List[str]] = None,
        session_id: str = "default",
        data_dir: Optional[str] = None,
        workload_type: Optional[str] = None,
        vault_path: Optional[str] = None,
        max_scratchpad_bytes: Optional[int] = None,
        max_scratchpad_tokens: Optional[int] = None,
    ) -> None:
        self.session_id = session_id
        self.data_dir = os.path.abspath(data_dir or default_data_dir())
        self.store = ZeroRotStore(self.data_dir)
        self.vault_path = vault_path
        self.immutable_paths = list(immutable_paths or ["meta.session_id"])
        self.max_scratchpad_bytes = max_scratchpad_bytes
        self.max_scratchpad_tokens = max_scratchpad_tokens

        if not self.store.has_session(session_id):
            if initial_state is None:
                initial_state = {
                    "meta": {"session_id": session_id, "step_counter": 1},
                    "runtime_state": {},
                }
            self.store.create_session(
                session_id=session_id,
                initial_state=initial_state,
                immutable_paths=self.immutable_paths,
                workload_type=workload_type,
            )
        else:
            self.immutable_paths = self.store.get_immutable_paths(session_id)

        # Compatibility aliases used by older callers and the CLI.
        session_dir = self.store.session_dir(session_id)
        self.state_file = os.path.join(session_dir, "active_scratchpad.json")
        self.lock_path = os.path.join(session_dir, "active_scratchpad.lock")
        self.audit_log = os.path.join(session_dir, "harness_audit.jsonl")

    def _read_state(self) -> Dict[str, Any]:
        return self.store.get_state(self.session_id)

    def _write_state(self, state: Dict[str, Any]) -> int:
        result = self.process_mutation_result(state)
        if not result.ok:
            raise ZeroRotError(str(result))
        return int(result.version or self.current_version())

    def _check_scratchpad_ceiling(self, state: Dict[str, Any]) -> Optional[str]:
        """Check if scratchpad exceeds configured limits. Returns error message or None."""
        if self.max_scratchpad_bytes is None and self.max_scratchpad_tokens is None:
            return None
        
        state_json = json.dumps(state, ensure_ascii=False)
        state_bytes = len(state_json.encode("utf-8"))
        state_tokens = estimate_text_tokens(state_json)
        
        violations = []
        if self.max_scratchpad_bytes is not None and state_bytes > self.max_scratchpad_bytes:
            violations.append(
                f"Scratchpad size {state_bytes} bytes exceeds limit of {self.max_scratchpad_bytes} bytes"
            )
        if self.max_scratchpad_tokens is not None and state_tokens > self.max_scratchpad_tokens:
            violations.append(
                f"Scratchpad size {state_tokens} tokens exceeds limit of {self.max_scratchpad_tokens} tokens"
            )
        
        if violations:
            return "; ".join(violations) + "."
        return None

    def current_version(self) -> int:
        return self.store.get_version(self.session_id)

    def process_mutation_result(
        self,
        proposed_state: Optional[Dict[str, Any]] = None,
        proposed_new_state: Optional[Dict[str, Any]] = None,
    ) -> MutationResult:
        payload = proposed_state if proposed_state is not None else proposed_new_state
        if not isinstance(payload, dict):
            return error_result("Proposed state must be a JSON object.", self.session_id)

        try:
            old_state = self.store.get_state(self.session_id)
            immutable_paths = self.store.get_immutable_paths(self.session_id)
            diff = compute_diff(old_state, payload)
            
            # Check immutable paths first
            violated = first_immutable_violation(diff, immutable_paths)
            if violated:
                hint = rejection_hint(violated, old_state, immutable_paths)
                message = f"Mutating immutable restriction '{violated}' is forbidden."
                self.store.record_rejection(self.session_id, diff, message)
                return rejected_result(
                    message=message,
                    diff=diff,
                    hint=hint,
                    session_id=self.session_id,
                    version=self.store.get_version(self.session_id),
                )
            
            # Check scratchpad ceiling
            ceiling_error = self._check_scratchpad_ceiling(payload)
            if ceiling_error:
                hint = (
                    f"{ceiling_error}\n"
                    "Reduce scratchpad size by removing data, truncating lists, or "
                    "deleting unnecessary keys. Lists and newly added keys count toward the limit.\n"
                    f"CURRENT_VALID_STATE:\n{json.dumps(old_state, indent=2)}"
                )
                self.store.record_rejection(self.session_id, diff, ceiling_error)
                return ceiling_exceeded_result(
                    message=ceiling_error,
                    diff=diff,
                    hint=hint,
                    session_id=self.session_id,
                    version=self.store.get_version(self.session_id),
                )

            version = self.store.commit_state(
                self.session_id,
                payload,
                diff,
                "State modified.",
            )
            return success_result(
                message="State modified.",
                diff=diff,
                version=version,
                session_id=self.session_id,
            )
        except Exception as exc:
            return error_result(f"Processing failed: {exc}", self.session_id)

    def process_mutation(
        self,
        proposed_state: Optional[Dict[str, Any]] = None,
        proposed_new_state: Optional[Dict[str, Any]] = None,
    ) -> str:
        return str(self.process_mutation_result(proposed_state, proposed_new_state))

    def assemble_payload(
        self,
        system_persona: str,
        user_prompt: str,
        knowledge_slice: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, str]]:
        """Hard erase: return a 2-message frame. History is never an argument."""
        current_state = self.store.get_state(self.session_id)
        
        # Check scratchpad ceiling before assembling payload
        ceiling_error = self._check_scratchpad_ceiling(current_state)
        if ceiling_error:
            raise ZeroRotError(
                f"Cannot assemble payload: {ceiling_error} "
                "Scratchpad must be reduced before the next turn."
            )
        
        system = (
            f"{system_persona}\n\nCRITICAL: You are running inside an O(1) stateless "
            "0(rot) sandbox frame. You must explicitly use tools to mutate the "
            "scratchpad JSON parameters. Do not rely on prior chat turns; they "
            "were discarded."
        )
        user_parts = [
            "=== VALIDATED_SCRATCHPAD_STATE ===",
            json.dumps(current_state, indent=2),
        ]
        if knowledge_slice is not None:
            user_parts.extend(
                [
                    "",
                    "=== COMPILED_KNOWLEDGE_BASE ===",
                    json.dumps(knowledge_slice, indent=2),
                ]
            )
        user_parts.extend(["", "=== NEW_DELTA_INPUT ===", user_prompt])
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": "\n".join(user_parts)},
        ]

    def inject_to_raw_payload(self, system_persona: str, user_prompt: str) -> List[Dict[str, str]]:
        return self.assemble_payload(system_persona, user_prompt)

    def inject_with_knowledge_context(
        self,
        system_persona: str,
        user_prompt: str,
        context_seeds: List[str],
    ) -> List[Dict[str, str]]:
        from zerorot.ontology_compiler import ZeroRotOntologyCompiler

        compiler = ZeroRotOntologyCompiler(
            vault_path=self.vault_path or os.path.join(self.data_dir, "knowledge_vault"),
            data_dir=self.data_dir,
        )
        knowledge_slice = compiler.query_context_slice(seed_terms=context_seeds, depth=1)
        return self.assemble_payload(system_persona, user_prompt, knowledge_slice)

    def spawn_stateless_subagent(
        self,
        specific_task: str,
        context_seeds: List[str],
        executor: Optional[Executor] = None,
    ) -> str:
        """Fork an isolated child session. Parent chat history is not copied."""
        from zerorot.ontology_compiler import ZeroRotOntologyCompiler

        child_id = f"{self.session_id}::sub::{uuid.uuid4().hex[:8]}"
        child_state = {
            "meta": {
                "session_id": child_id,
                "parent_session_id": self.session_id,
                "workflow_type": "PTC_SUBAGENT",
                "step_counter": 1,
            },
            "task": {"instruction": specific_task, "seeds": list(context_seeds)},
            "runtime_state": {"execution_status": "ISOLATED"},
        }
        child = ZeroRotAdapter(
            initial_state=child_state,
            immutable_paths=["meta.session_id", "meta.parent_session_id"],
            session_id=child_id,
            data_dir=self.data_dir,
            workload_type="ptc_subagent",
            vault_path=self.vault_path,
        )
        compiler = ZeroRotOntologyCompiler(
            vault_path=self.vault_path or os.path.join(self.data_dir, "knowledge_vault"),
            data_dir=self.data_dir,
        )
        knowledge_slice = compiler.query_context_slice(seed_terms=context_seeds, depth=1)
        payload = child.assemble_payload(
            system_persona="You are an isolated 0(rot) micro-worker. You cannot see parent chat history.",
            user_prompt=specific_task,
            knowledge_slice=knowledge_slice,
        )
        if executor is not None:
            output = executor(payload)
        else:
            output = (
                f"Isolated dry-run completed for '{specific_task}' "
                f"using seeds {context_seeds}."
            )

        result = {
            "child_session_id": child_id,
            "parent_session_id": self.session_id,
            "parent_history_included": False,
            "payload_message_count": len(payload),
            "payload_tokens": estimate_messages_tokens(payload),
            "knowledge_slice_keys": sorted(knowledge_slice.keys()),
            "output": output,
        }
        return json.dumps(result, ensure_ascii=False)

    def rollback(self, to_version: int) -> Dict[str, Any]:
        return self.store.rollback(self.session_id, to_version)

    def audit_log_events(self) -> List[Dict[str, Any]]:
        return self.store.list_audit(self.session_id)

    def payload_metrics(self, system_persona: str, user_prompt: str) -> Dict[str, int]:
        messages = self.assemble_payload(system_persona, user_prompt)
        return {
            "message_count": len(messages),
            "char_count": payload_char_count(messages),
            "token_estimate": estimate_messages_tokens(messages),
            "state_version": self.current_version(),
        }
    
    def assemble_with_receipt(
        self,
        system_persona: str,
        user_prompt: str,
        knowledge_slice: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[Dict[str, str]], AssemblyReceipt]:
        """Assemble payload and return it with a receipt of metadata."""
        payload = self.assemble_payload(system_persona, user_prompt, knowledge_slice)
        
        current_state = self.store.get_state(self.session_id)
        state_json = json.dumps(current_state, ensure_ascii=False)
        scratchpad_bytes = len(state_json.encode("utf-8"))
        scratchpad_tokens = estimate_text_tokens(state_json)
        
        ceiling_error = self._check_scratchpad_ceiling(current_state)
        ceiling_respected = ceiling_error is None
        
        receipt = AssemblyReceipt(
            message_count=len(payload),
            token_estimate=estimate_messages_tokens(payload),
            scratchpad_bytes=scratchpad_bytes,
            scratchpad_tokens=scratchpad_tokens,
            ceiling_respected=ceiling_respected,
            version=self.current_version(),
        )
        
        return payload, receipt
    
    def query_fact(self, key: str, version: Optional[int] = None) -> Optional[Any]:
        """Query a single fact from the scratchpad by dotted key path.
        
        Returns the value at the specified path, or None if not found.
        Does not return the full state or chat history.
        """
        from zerorot.jsonutil import get_by_path
        
        if version is None:
            state = self.store.get_state(self.session_id)
        else:
            state = self.store.get_state_at(self.session_id, version)
        
        return get_by_path(state, key)
    
    def from_traditional_history(
        self,
        system_persona: str,
        chat_history: List[Dict[str, str]],
        new_user_delta: str,
        auto_commit: bool = True,
    ) -> Tuple[List[Dict[str, str]], AssemblyReceipt]:
        """Drop-in adapter: convert a growing chat transcript to bounded payload.
        
        Takes a traditional append-only chat history and the new user delta,
        extracts state from the last assistant turn (if any), and returns
        only the bounded two-message payload (system + scratchpad + this turn).
        
        The prior transcript is NOT copied into the outgoing messages.
        
        Args:
            system_persona: System instructions
            chat_history: Traditional chat history (list of {role, content})
            new_user_delta: The new user input for this turn
            auto_commit: If True, automatically commit the extracted state
        
        Returns:
            (payload, receipt): Two-message payload and metadata receipt
        """
        # Extract the last assistant response if present
        last_assistant = None
        for message in reversed(chat_history):
            if message.get("role") == "assistant":
                last_assistant = message.get("content", "")
                break
        
        # Try to extract structured state from the last assistant turn
        if last_assistant:
            try:
                from zerorot.jsonutil import parse_llm_json
                extracted = parse_llm_json(last_assistant)
                if auto_commit and isinstance(extracted, dict):
                    result = self.process_mutation_result(extracted)
                    if not result.ok:
                        # If the extracted state is invalid, just increment the counter
                        state = self.store.get_state(self.session_id)
                        if "meta" in state and "step_counter" in state["meta"]:
                            state["meta"]["step_counter"] += 1
                        self.process_mutation_result(state)
            except (ValueError, json.JSONDecodeError):
                # No structured state in the last turn, just increment counter
                state = self.store.get_state(self.session_id)
                if "meta" in state and "step_counter" in state["meta"]:
                    state["meta"]["step_counter"] += 1
                    self.process_mutation_result(state)
        
        # Assemble the bounded payload (ignores the chat_history entirely)
        return self.assemble_with_receipt(system_persona, new_user_delta)

    def get_langchain_tool(self) -> _StructuredTool | str:
        try:
            from langchain.tools import StructuredTool
            from pydantic import BaseModel, Field

            class ZeroRotSchema(BaseModel):
                proposed_new_state: dict = Field(
                    description="The complete updated JSON state dictionary frame."
                )

            def _mutate(proposed_new_state: dict) -> str:
                return self.process_mutation(proposed_new_state=proposed_new_state)

            return StructuredTool.from_function(
                func=_mutate,
                name="ZeroRot_Update_State",
                description="Propose structural mutations to the system runtime scratchpad.",
                args_schema=ZeroRotSchema,
            )
        except ImportError:
            return "LangChain is not installed locally."

    def get_crewai_tool(self) -> _StructuredTool | str:
        return self.get_langchain_tool()


class ZeroRotHEVSEngine:
    """Compatibility wrapper around ZeroRotAdapter for older call sites."""

    def __init__(
        self,
        state_path: str = "active_scratchpad.json",
        lock_path: str = "active_scratchpad.lock",
        session_id: str = "hevs",
        data_dir: Optional[str] = None,
        initial_state: Optional[Dict[str, Any]] = None,
        immutable_paths: Optional[List[str]] = None,
    ):
        resolved_dir = data_dir
        if resolved_dir is None:
            parent = os.path.dirname(os.path.abspath(state_path))
            resolved_dir = parent if parent else default_data_dir()
        self.adapter = ZeroRotAdapter(
            initial_state=initial_state,
            immutable_paths=immutable_paths,
            session_id=session_id,
            data_dir=resolved_dir,
        )
        self.state_path = self.adapter.state_file
        self.lock_path = lock_path or self.adapter.lock_path
        self.audit_log = self.adapter.audit_log

    def hard_erase_and_assemble(self, system_persona: str, delta_input: str) -> List[Dict[str, str]]:
        return self.adapter.assemble_payload(system_persona, delta_input)

    def validate_and_commit(self, proposed_state: Dict[str, Any], immutable_paths: List[str]) -> str:
        if immutable_paths:
            self.adapter.immutable_paths = list(immutable_paths)
            if self.adapter.store.has_session(self.adapter.session_id):
                # Session already carries stored guardrails; honor the caller's list
                # for this commit only by temporarily checking against it.
                old = self.adapter.store.get_state(self.adapter.session_id)
                diff = compute_diff(old, proposed_state)
                violated = first_immutable_violation(diff, immutable_paths)
                if violated:
                    hint = rejection_hint(violated, old, immutable_paths)
                    message = f"Mutation to immutable path '{violated}' was blocked."
                    self.adapter.store.record_rejection(self.adapter.session_id, diff, message)
                    return str(
                        rejected_result(
                            message=message,
                            diff=diff,
                            hint=hint,
                            session_id=self.adapter.session_id,
                            version=self.adapter.current_version(),
                        )
                    )
        return self.adapter.process_mutation(proposed_state)
