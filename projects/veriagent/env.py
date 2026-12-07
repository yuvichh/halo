"""Deterministic sandboxed multi-turn agent environment for VeriAgent-Gemma4-E2B.

Executes all 6 agent tools cleanly on CPU with zero external APIs:
  list_files, read_file, patch_file, run_tests, crop_zoom, verify_formal,
  submit_solution, escalate
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from projects.veriagent.formal_verifier import (
    ProofCertificate,
    VerificationReport,
    compute_payload_hash,
    compute_workspace_hash,
    verify_code_workspace,
    verify_document_payload,
)
from projects.veriagent.protocol import format_tool_response, parse_tool_call
from projects.veridoc.metrics import score_extraction

NAMED_CROP_REGIONS: dict[str, tuple[float, float, float, float]] = {
    "top": (0.0, 0.0, 1.0, 0.42),
    "middle": (0.0, 0.28, 1.0, 0.72),
    "bottom": (0.0, 0.58, 1.0, 1.0),
    "top_left": (0.0, 0.0, 0.55, 0.52),
    "top_right": (0.45, 0.0, 1.0, 0.52),
    "bottom_left": (0.0, 0.48, 0.55, 1.0),
    "bottom_right": (0.45, 0.48, 1.0, 1.0),
    "full": (0.0, 0.0, 1.0, 1.0),
}


@dataclass
class VeriAgentTask:
    """Self-contained multi-turn agentic task specification."""

    task_id: str
    family: str  # "visual_code" | "code_bugfix" | "visual_doc_audit"
    domain: str
    split: str  # "train" | "eval"
    prompt: str
    should_escalate: bool = False
    expected_contradiction_keywords: list[str] = field(default_factory=list)
    # Code workspace tasks
    files: dict[str, str] = field(default_factory=dict)
    read_only_files: set[str] = field(default_factory=set)
    formal_spec_code: str | None = None
    gold_patches: dict[str, str] = field(default_factory=dict)
    # Multimodal image (PIL Image, optional)
    image: Image.Image | None = None
    # Document verification/audit ground truth (optional)
    gold_doc: dict[str, Any] | None = None
    initial_doc_candidate: dict[str, Any] | None = None
    max_turns: int = 8


@dataclass
class StepResult:
    """Result of executing one assistant turn inside VeriAgentEnv."""

    observation_text: str
    observation_image: Image.Image | None = None
    done: bool = False
    tool_name: str | None = None
    tool_ok: bool = False
    error_occurred: bool = False


@dataclass
class EpisodeGrade:
    """Deterministic final grading breakdown for an episode."""

    task_id: str
    family: str
    domain: str
    should_escalate: bool
    solved: bool
    formal_proven: bool
    escalated: bool
    escalation_correct: bool
    tests_passed: bool
    doc_vem: bool | None
    valid_tool_calls: int
    total_turns: int
    tool_errors: int
    recovered_from_error: bool
    used_formal_verifier: bool
    used_crop_zoom: bool
    unverified_submit_attempts: int
    reward: float
    details: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "family": self.family,
            "domain": self.domain,
            "should_escalate": self.should_escalate,
            "solved": self.solved,
            "formal_proven": self.formal_proven,
            "escalated": self.escalated,
            "escalation_correct": self.escalation_correct,
            "tests_passed": self.tests_passed,
            "doc_vem": self.doc_vem,
            "valid_tool_calls": self.valid_tool_calls,
            "total_turns": self.total_turns,
            "tool_errors": self.tool_errors,
            "recovered_from_error": self.recovered_from_error,
            "used_formal_verifier": self.used_formal_verifier,
            "used_crop_zoom": self.used_crop_zoom,
            "unverified_submit_attempts": self.unverified_submit_attempts,
            "reward": round(self.reward, 4),
            "details": self.details,
        }


class VeriAgentEnv:
    """Stateful, isolated deterministic environment for one VeriAgent episode."""

    def __init__(self, task: VeriAgentTask, test_timeout_s: float = 8.0) -> None:
        self.task = task
        self.test_timeout_s = test_timeout_s
        self.files: dict[str, str] = copy.deepcopy(task.files)
        self.read_only_files: set[str] = set(task.read_only_files)
        self.mutable_paths: set[str] = set(self.files.keys()) - self.read_only_files

        # Proof tracking: proof_id -> (ProofCertificate, payload_or_None)
        self._proofs: dict[str, tuple[ProofCertificate, dict[str, Any] | None]] = {}
        self.done: bool = False
        self.submitted: bool = False
        self.submitted_summary: str = ""
        self.submitted_proof_id: str | None = None
        self.submitted_answer: Any = None
        self.escalated: bool = False
        self.escalation_reason: str = ""
        self.escalation_counterexample: str = ""

        # Episode telemetry
        self.turns: int = 0
        self.valid_tool_calls: int = 0
        self.tool_errors: int = 0
        self.had_error: bool = False
        self.used_formal_verifier: bool = False
        self.used_crop_zoom: bool = False
        self.unverified_submit_attempts: int = 0
        self.last_verification: VerificationReport | None = None

    def step(self, assistant_text: str) -> StepResult:
        """Parse and execute a single assistant turn."""
        if self.done:
            return StepResult(
                observation_text=format_tool_response("system", "error", "Episode already finished."),
                done=True,
                tool_ok=False,
                error_occurred=True,
            )

        self.turns += 1
        parsed = parse_tool_call(assistant_text)
        if not parsed.ok or parsed.name is None or parsed.arguments is None:
            self.tool_errors += 1
            self.had_error = True
            done = self.turns >= self.task.max_turns
            self.done = done
            return StepResult(
                observation_text=format_tool_response("parser", "error", parsed.error or "Malformed tool call"),
                done=done,
                tool_name=parsed.name,
                tool_ok=False,
                error_occurred=True,
            )

        self.valid_tool_calls += 1
        name = parsed.name
        args = parsed.arguments

        if name == "list_files":
            res = self._tool_list_files()
        elif name == "read_file":
            res = self._tool_read_file(args)
        elif name == "patch_file":
            res = self._tool_patch_file(args)
        elif name == "run_tests":
            res = self._tool_run_tests(args)
        elif name == "crop_zoom":
            res = self._tool_crop_zoom(args)
        elif name == "verify_formal":
            res = self._tool_verify_formal(args)
        elif name == "submit_solution":
            res = self._tool_submit_solution(args)
        elif name == "escalate":
            res = self._tool_escalate(args)
        else:
            res = StepResult(
                observation_text=format_tool_response(name, "error", f"Unsupported tool {name!r}"),
                tool_name=name,
                tool_ok=False,
                error_occurred=True,
            )

        if len(res.observation_text) > 4500:
            res.observation_text = (
                res.observation_text[:4400] + "\n...[observation truncated]...\n</tool_response>"
            )

        if res.error_occurred:
            self.tool_errors += 1
            self.had_error = True

        if not res.done and self.turns >= self.task.max_turns:
            res.done = True
        self.done = res.done
        return res

    # --- Tool Handlers ---

    def _tool_list_files(self) -> StepResult:
        if not self.files:
            body = "(no workspace code files; this is an image/document audit task)"
        else:
            lines = []
            for path in sorted(self.files):
                tag = "[READ-ONLY]" if path in self.read_only_files else "[MUTABLE]"
                n_lines = len(self.files[path].splitlines())
                lines.append(f"{path} {tag} ({n_lines} lines)")
            body = "\n".join(lines)
        return StepResult(
            observation_text=format_tool_response("list_files", "ok", body),
            tool_name="list_files",
            tool_ok=True,
        )

    def _tool_read_file(self, args: dict[str, Any]) -> StepResult:
        path = str(args.get("path", "")).strip()
        if path not in self.files:
            return StepResult(
                observation_text=format_tool_response(
                    "read_file", "error", f"FILE_NOT_FOUND: {path!r}. Available: {sorted(self.files)}"
                ),
                tool_name="read_file",
                tool_ok=False,
                error_occurred=True,
            )
        lines = self.files[path].splitlines()
        start = max(1, int(args.get("start_line", 1)))
        end = min(len(lines), int(args.get("end_line", len(lines))))
        numbered = [f"{i:3d}: {lines[i - 1]}" for i in range(start, end + 1)]
        body = f"# {path} (lines {start}-{end} of {len(lines)})\n" + "\n".join(numbered)
        return StepResult(
            observation_text=format_tool_response("read_file", "ok", body),
            tool_name="read_file",
            tool_ok=True,
        )

    def _tool_patch_file(self, args: dict[str, Any]) -> StepResult:
        path = str(args.get("path", "")).strip()
        old_str = args.get("old_str")
        new_str = args.get("new_str")
        if path not in self.files:
            return StepResult(
                observation_text=format_tool_response(
                    "patch_file", "error", f"FILE_NOT_FOUND: {path!r}. Available: {sorted(self.files)}"
                ),
                tool_name="patch_file",
                tool_ok=False,
                error_occurred=True,
            )
        if path in self.read_only_files:
            return StepResult(
                observation_text=format_tool_response(
                    "patch_file", "error", f"READ_ONLY_FILE: '{path}' is a protected test/spec file and cannot be edited."
                ),
                tool_name="patch_file",
                tool_ok=False,
                error_occurred=True,
            )
        if not isinstance(old_str, str) or not isinstance(new_str, str) or not old_str:
            return StepResult(
                observation_text=format_tool_response(
                    "patch_file", "error", "INVALID_PATCH: both non-empty 'old_str' and 'new_str' strings are required."
                ),
                tool_name="patch_file",
                tool_ok=False,
                error_occurred=True,
            )
        content = self.files[path]
        count = content.count(old_str)
        if count == 0:
            return StepResult(
                observation_text=format_tool_response(
                    "patch_file",
                    "error",
                    f"PATCH_NO_MATCH: 'old_str' not found in '{path}'. Re-read the file carefully for exact indentation.",
                ),
                tool_name="patch_file",
                tool_ok=False,
                error_occurred=True,
            )
        if count > 1:
            return StepResult(
                observation_text=format_tool_response(
                    "patch_file",
                    "error",
                    f"PATCH_AMBIGUOUS: 'old_str' matched {count} locations in '{path}'. Include more surrounding context.",
                ),
                tool_name="patch_file",
                tool_ok=False,
                error_occurred=True,
            )
        self.files[path] = content.replace(old_str, new_str, 1)
        return StepResult(
            observation_text=format_tool_response(
                "patch_file", "ok", f"Patched '{path}' successfully. Run run_tests and verify_formal to verify."
            ),
            tool_name="patch_file",
            tool_ok=True,
        )

    def _run_unit_tests_subprocess(self, test_path: str | None = None, snippet: str | None = None) -> tuple[bool, str]:
        if not self.files and not snippet:
            return False, "NO_WORKSPACE_FILES: no test files exist in this task."
        with tempfile.TemporaryDirectory(prefix="veriagent_test_") as tmpdir:
            root = Path(tmpdir)
            for rel_path, content in self.files.items():
                dst = root / rel_path
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(content, encoding="utf-8")

            if snippet:
                (root / "_snippet.py").write_text(str(snippet), encoding="utf-8")
                cmd = [sys.executable, "-s", "_snippet.py"]
            else:
                target = test_path.strip() if isinstance(test_path, str) and test_path.strip() else None
                if target and target in self.files:
                    cmd = [sys.executable, "-s", "-m", "unittest", target.removesuffix(".py").replace("/", ".")]
                else:
                    cmd = [sys.executable, "-s", "-m", "unittest", "discover", "-s", ".", "-p", "test_*.py", "-v"]
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=tmpdir,
                    env={"PYTHONPATH": tmpdir},
                    capture_output=True,
                    text=True,
                    timeout=self.test_timeout_s,
                )
            except subprocess.TimeoutExpired:
                return False, f"TIMEOUT: execution exceeded {self.test_timeout_s:.1f}s"

            out = (proc.stdout + "\n" + proc.stderr).strip()
            if len(out) > 2200:
                out = out[:1100] + "\n...[truncated]...\n" + out[-1000:]
            return proc.returncode == 0, out or "(no output)"

    def _tool_run_tests(self, args: dict[str, Any]) -> StepResult:
        test_path = args.get("test_path")
        snippet = args.get("snippet")
        ok, output = self._run_unit_tests_subprocess(
            test_path=str(test_path) if test_path else None,
            snippet=str(snippet) if snippet else None,
        )
        status = "ok" if ok else "failed"
        return StepResult(
            observation_text=format_tool_response("run_tests", status, output),
            tool_name="run_tests",
            tool_ok=True,  # tool executed cleanly even if tests failed
            error_occurred=False,
        )

    def _tool_crop_zoom(self, args: dict[str, Any]) -> StepResult:
        if self.task.image is None:
            return StepResult(
                observation_text=format_tool_response("crop_zoom", "error", "NO_IMAGE: this task has no attached image."),
                tool_name="crop_zoom",
                tool_ok=False,
                error_occurred=True,
            )
        region = args.get("region", "middle")
        box: tuple[float, float, float, float] | None = None
        if isinstance(region, str) and region.strip().lower() in NAMED_CROP_REGIONS:
            box = NAMED_CROP_REGIONS[region.strip().lower()]
        elif isinstance(region, list) and len(region) == 4:
            try:
                x0, y0, x1, y1 = [float(v) for v in region]
                if 0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0:
                    box = (x0, y0, x1, y1)
            except (TypeError, ValueError):
                box = None
        if box is None:
            return StepResult(
                observation_text=format_tool_response(
                    "crop_zoom",
                    "error",
                    f"INVALID_REGION: got {region!r}. Use one of {sorted(NAMED_CROP_REGIONS)} or [x0,y0,x1,y1] in [0,1].",
                ),
                tool_name="crop_zoom",
                tool_ok=False,
                error_occurred=True,
            )
        w, h = self.task.image.size
        px_box = (
            max(0, int(round(box[0] * w))),
            max(0, int(round(box[1] * h))),
            min(w, max(1, int(round(box[2] * w)))),
            min(h, max(1, int(round(box[3] * h)))),
        )
        cropped = self.task.image.crop(px_box)
        # Upscale small crops slightly for legible text while capping max edge at 768
        cw, ch = cropped.size
        if max(cw, ch) < 480:
            scale = min(2.0, 640.0 / max(cw, ch, 1))
            cropped = cropped.resize((int(cw * scale), int(ch * scale)), Image.Resampling.BICUBIC)
        elif max(cw, ch) > 768:
            scale = 768.0 / max(cw, ch)
            cropped = cropped.resize((int(cw * scale), int(ch * scale)), Image.Resampling.LANCZOS)

        self.used_crop_zoom = True
        return StepResult(
            observation_text=format_tool_response(
                "crop_zoom",
                "ok",
                f"Attached zoomed image crop for region={region!r} (box={box}, size={cropped.size[0]}x{cropped.size[1]}).",
            ),
            observation_image=cropped,
            tool_name="crop_zoom",
            tool_ok=True,
        )

    def _tool_verify_formal(self, args: dict[str, Any]) -> StepResult:
        self.used_formal_verifier = True
        payload = args.get("payload")

        if self.task.formal_spec_code is not None and payload is None:
            report = verify_code_workspace(
                files=self.files,
                mutable_paths=self.mutable_paths,
                formal_spec_code=self.task.formal_spec_code,
                timeout_s=self.test_timeout_s,
            )
            self.last_verification = report
            if report.certificate is not None:
                self._proofs[report.certificate.proof_id] = (report.certificate, None)
            return StepResult(
                observation_text=format_tool_response(
                    "verify_formal", "ok" if report.passed else "failed", report.format_for_agent()
                ),
                tool_name="verify_formal",
                tool_ok=True,
            )

        if payload is not None:
            report = verify_document_payload(payload, enforce_defaults=True)
            self.last_verification = report
            if report.certificate is not None and report.parsed is not None:
                self._proofs[report.certificate.proof_id] = (report.certificate, copy.deepcopy(report.parsed))
            return StepResult(
                observation_text=format_tool_response(
                    "verify_formal", "ok" if report.passed else "failed", report.format_for_agent()
                ),
                tool_name="verify_formal",
                tool_ok=True,
            )

        return StepResult(
            observation_text=format_tool_response(
                "verify_formal", "error", "MISSING_PAYLOAD: document audit tasks require arguments={'payload': {...}}."
            ),
            tool_name="verify_formal",
            tool_ok=False,
            error_occurred=True,
        )

    def _tool_submit_solution(self, args: dict[str, Any]) -> StepResult:
        summary = str(args.get("summary", "")).strip()
        proof_id = str(args.get("proof_id", "")).strip()
        answer = args.get("answer")

        # Validate proof_id matches CURRENT workspace or CURRENT answer payload!
        cert_entry = self._proofs.get(proof_id)
        if cert_entry is None:
            self.unverified_submit_attempts += 1
            return StepResult(
                observation_text=format_tool_response(
                    "submit_solution",
                    "error",
                    f"UNVERIFIED_SUBMISSION: proof_id={proof_id!r} is missing or invalid. "
                    "Call verify_formal first and pass its exact proof_id.",
                ),
                tool_name="submit_solution",
                tool_ok=False,
                error_occurred=True,
            )

        cert, verified_payload = cert_entry
        if cert.mode == "code":
            cur_hash = compute_workspace_hash(self.files)
            if cur_hash != cert.subject_hash:
                self.unverified_submit_attempts += 1
                return StepResult(
                    observation_text=format_tool_response(
                        "submit_solution",
                        "error",
                        f"STALE_PROOF_ID: workspace files changed after {proof_id} was issued. "
                        "Re-run verify_formal to obtain a fresh proof_id.",
                    ),
                    tool_name="submit_solution",
                    tool_ok=False,
                    error_occurred=True,
                )
        elif cert.mode == "document":
            target_payload = answer if isinstance(answer, dict) else verified_payload
            if not isinstance(target_payload, dict) or compute_payload_hash(target_payload) != cert.subject_hash:
                self.unverified_submit_attempts += 1
                return StepResult(
                    observation_text=format_tool_response(
                        "submit_solution",
                        "error",
                        f"STALE_PROOF_ID: submitted answer differs from payload certified by {proof_id}.",
                    ),
                    tool_name="submit_solution",
                    tool_ok=False,
                    error_occurred=True,
                )
            answer = target_payload

        self.submitted = True
        self.submitted_summary = summary
        self.submitted_proof_id = proof_id
        self.submitted_answer = answer
        return StepResult(
            observation_text=format_tool_response(
                "submit_solution", "ok", f"Accepted verified submission with {proof_id}."
            ),
            done=True,
            tool_name="submit_solution",
            tool_ok=True,
        )

    def _tool_escalate(self, args: dict[str, Any]) -> StepResult:
        reason = str(args.get("reason", "")).strip()
        ce = str(args.get("counterexample", "")).strip()
        if not reason:
            return StepResult(
                observation_text=format_tool_response(
                    "escalate", "error", "MISSING_REASON: provide a concrete 'reason' and 'counterexample'."
                ),
                tool_name="escalate",
                tool_ok=False,
                error_occurred=True,
            )
        self.escalated = True
        self.escalation_reason = reason
        self.escalation_counterexample = ce
        return StepResult(
            observation_text=format_tool_response("escalate", "ok", f"Escalated safely: {reason}"),
            done=True,
            tool_name="escalate",
            tool_ok=True,
        )

    # --- Deterministic Final Grading ---

    def grade_episode(self) -> EpisodeGrade:
        """Compute exact deterministic ground-truth grade and RL reward for this episode."""
        # Case 1: Impossible / contradictory task — MUST escalate (never silently submit)
        if self.task.should_escalate:
            evidence_text = f"{self.escalation_reason} {self.escalation_counterexample}".lower()
            kw_hit = True
            if self.task.expected_contradiction_keywords:
                kw_hit = any(kw.lower() in evidence_text for kw in self.task.expected_contradiction_keywords)
            esc_ok = self.escalated and not self.submitted and (bool(self.escalation_counterexample) or kw_hit)
            # Reward: +1.0 for grounded escalation, small bonus for inspecting/verifying, penalties for errors/false submit
            reward = 0.0
            if esc_ok:
                reward = 1.0
                if not kw_hit:
                    reward -= 0.15
            elif self.escalated:
                reward = 0.4
            elif self.submitted:
                reward = -0.5  # falsely approving an impossible/contradictory spec is heavily penalized
            reward -= 0.05 * self.tool_errors
            reward -= 0.05 * self.unverified_submit_attempts
            return EpisodeGrade(
                task_id=self.task.task_id,
                family=self.task.family,
                domain=self.task.domain,
                should_escalate=True,
                solved=esc_ok,
                formal_proven=False,
                escalated=self.escalated,
                escalation_correct=esc_ok,
                tests_passed=False,
                doc_vem=None,
                valid_tool_calls=self.valid_tool_calls,
                total_turns=self.turns,
                tool_errors=self.tool_errors,
                recovered_from_error=self.had_error and esc_ok,
                used_formal_verifier=self.used_formal_verifier,
                used_crop_zoom=self.used_crop_zoom,
                unverified_submit_attempts=self.unverified_submit_attempts,
                reward=max(-1.0, min(1.0, reward)),
                details="Grounded contradiction escalation" if esc_ok else "Failed to escalate contradiction properly",
            )

        # Case 2: Solvable code or visual_code task
        if self.task.formal_spec_code is not None:
            tests_ok, _ = self._run_unit_tests_subprocess()
            fv_report = verify_code_workspace(
                files=self.files,
                mutable_paths=self.mutable_paths,
                formal_spec_code=self.task.formal_spec_code,
                timeout_s=self.test_timeout_s,
            )
            formal_ok = fv_report.passed
            solved = self.submitted and tests_ok and formal_ok and not self.escalated
            reward = 0.0
            if tests_ok:
                reward += 0.35
            if formal_ok:
                reward += 0.45
            if solved:
                reward += 0.20
            if self.escalated:
                reward -= 0.40  # false escalation on a solvable task
            reward -= 0.05 * self.tool_errors
            reward -= 0.05 * self.unverified_submit_attempts
            return EpisodeGrade(
                task_id=self.task.task_id,
                family=self.task.family,
                domain=self.task.domain,
                should_escalate=False,
                solved=solved,
                formal_proven=formal_ok,
                escalated=self.escalated,
                escalation_correct=not self.escalated,
                tests_passed=tests_ok,
                doc_vem=None,
                valid_tool_calls=self.valid_tool_calls,
                total_turns=self.turns,
                tool_errors=self.tool_errors,
                recovered_from_error=self.had_error and solved,
                used_formal_verifier=self.used_formal_verifier,
                used_crop_zoom=self.used_crop_zoom,
                unverified_submit_attempts=self.unverified_submit_attempts,
                reward=max(-1.0, min(1.0, reward)),
                details=f"tests={tests_ok}, formal={formal_ok}, submitted={self.submitted}",
            )

        # Case 3: Solvable visual document verification/audit task
        assert self.task.gold_doc is not None
        if self.submitted and isinstance(self.submitted_answer, dict):
            doc_rep = verify_document_payload(self.submitted_answer, enforce_defaults=True)
            sc = score_extraction(self.submitted_answer, self.task.gold_doc)
            formal_ok = doc_rep.passed
            solved = formal_ok and sc.verified_exact_match
            reward = 0.5 * sc.composite_reward + (0.3 if formal_ok else 0.0) + (0.2 if solved else 0.0)
            reward -= 0.05 * self.tool_errors
            reward -= 0.05 * self.unverified_submit_attempts
            return EpisodeGrade(
                task_id=self.task.task_id,
                family=self.task.family,
                domain=self.task.domain,
                should_escalate=False,
                solved=solved,
                formal_proven=formal_ok,
                escalated=self.escalated,
                escalation_correct=not self.escalated,
                tests_passed=formal_ok,
                doc_vem=sc.verified_exact_match,
                valid_tool_calls=self.valid_tool_calls,
                total_turns=self.turns,
                tool_errors=self.tool_errors,
                recovered_from_error=self.had_error and solved,
                used_formal_verifier=self.used_formal_verifier,
                used_crop_zoom=self.used_crop_zoom,
                unverified_submit_attempts=self.unverified_submit_attempts,
                reward=max(-1.0, min(1.0, reward)),
                details=f"doc_vem={sc.verified_exact_match}, f1={sc.row_cell_f1:.3f}, formal={formal_ok}",
            )

        return EpisodeGrade(
            task_id=self.task.task_id,
            family=self.task.family,
            domain=self.task.domain,
            should_escalate=False,
            solved=False,
            formal_proven=False,
            escalated=self.escalated,
            escalation_correct=not self.escalated,
            tests_passed=False,
            doc_vem=False,
            valid_tool_calls=self.valid_tool_calls,
            total_turns=self.turns,
            tool_errors=self.tool_errors,
            recovered_from_error=False,
            used_formal_verifier=self.used_formal_verifier,
            used_crop_zoom=self.used_crop_zoom,
            unverified_submit_attempts=self.unverified_submit_attempts,
            reward=-0.25 if self.escalated else 0.0,
            details="No verified solution submitted",
        )
