"""Comprehensive CPU tests for VeriAgent protocol, formal verifier, MUS localization,
sandbox environment, and every train + eval task domain (zero GPU required)."""

from __future__ import annotations

import copy
from PIL import Image

from projects.veriagent.env import VeriAgentEnv
from projects.veriagent.formal_verifier import (
    audit_python_ast,
    verify_code_workspace,
    verify_document_payload,
)
from projects.veriagent.protocol import format_tool_call, parse_tool_call
from projects.veriagent.tasks.code_tasks import (
    EVAL_CODE_DOMAINS,
    TRAIN_CODE_DOMAINS,
    build_code_tasks,
)
from projects.veriagent.tasks.doc_audit_tasks import make_doc_audit_task
from projects.veriagent.tasks.visual_code_tasks import (
    EVAL_VISUAL_CODE_DOMAINS,
    TRAIN_VISUAL_CODE_DOMAINS,
    build_visual_code_tasks,
)


def test_protocol_parse_valid_and_malformed():
    turn = format_tool_call("read_file", {"path": "allocator.py"}, thought="Inspecting source.")
    parsed = parse_tool_call(turn)
    assert parsed.ok and parsed.name == "read_file" and parsed.arguments == {"path": "allocator.py"}
    assert "Inspecting" in parsed.thought

    # Reject missing, unknown, and multi-call turns
    assert not parse_tool_call("No tool call here").ok
    assert not parse_tool_call('<tool_call>{"name": "rm_rf", "arguments": {}}</tool_call>').ok
    dup = format_tool_call("list_files", {}) + "\n" + format_tool_call("run_tests", {})
    assert not parse_tool_call(dup).ok


def test_zero_train_eval_domain_overlap():
    assert set(TRAIN_CODE_DOMAINS).isdisjoint(set(EVAL_CODE_DOMAINS))
    assert set(TRAIN_VISUAL_CODE_DOMAINS).isdisjoint(set(EVAL_VISUAL_CODE_DOMAINS))


def test_document_formal_verifier_mus_localization_and_bounds():
    # 1. Valid 2D matrix document -> PROVEN with SHA-256 proof_id
    doc = {
        "doc_type": "table",
        "metadata": {"entity": "Acme", "doc_id": "Q-2025", "date": "2025-02-28", "currency": "USD"},
        "columns": ["dept", "q1", "q2", "total"],
        "rows": [
            ["Eng", 100.0, 200.0, 300.0],
            ["Ops", 50.0, 75.0, 125.0],
        ],
        "totals": {"q1": 150.0, "q2": 275.0, "total": 425.0},
        "checks": [
            {"kind": "row_sum", "cols": ["q1", "q2"], "total_col": "total"},
            {"kind": "col_sum", "col": "q1", "equals": "totals.q1"},
            {"kind": "col_sum", "col": "q2", "equals": "totals.q2"},
            {"kind": "col_sum", "col": "total", "equals": "totals.total"},
        ],
    }
    rep_ok = verify_document_payload(doc)
    assert rep_ok.passed and rep_ok.certificate is not None
    assert rep_ok.certificate.proof_id.startswith("PROOF-")

    # 2. Corrupt a single cell (row 1, col q2: 75 -> 95, residual +20) -> MUS pinpoints EXACT cell!
    bad = copy.deepcopy(doc)
    bad["rows"][1][2] = 95.0
    rep_bad = verify_document_payload(bad)
    assert not rep_bad.passed
    assert any("MUS_SINGLE_CELL_FAULT" in lf and "row=1" in lf and "q2" in lf and "75.00" in lf for lf in rep_bad.localized_faults)

    # 3. Invalid calendar date (Feb 30) caught strictly
    bad_date = copy.deepcopy(doc)
    bad_date["metadata"]["date"] = "2025-02-30"
    rep_date = verify_document_payload(bad_date)
    assert not rep_date.passed
    assert any("INVALID_CALENDAR_DATE" in d for d in rep_date.diagnostics)

    # 4. Invoice line-item MUS fault localization + tax bound check
    inv = {
        "doc_type": "invoice",
        "metadata": {"entity": "Northstar", "doc_id": "INV-1", "date": "2025-03-15", "currency": "USD"},
        "columns": ["item", "qty", "unit_price", "amount"],
        "rows": [["Widget", 3, 20.0, 70.0], ["Cable", 2, 10.0, 20.0]],  # Widget amount corrupted 60 -> 70
        "totals": {"subtotal": 80.0, "tax": 8.0, "total": 88.0},
        "checks": [],  # anti-gaming: empty checks still caught!
    }
    rep_inv = verify_document_payload(inv, enforce_defaults=True)
    assert not rep_inv.passed
    assert any("MUS_LINE_AMOUNT_FAULT" in lf and "row=0" in lf and "60.00" in lf for lf in rep_inv.localized_faults)


def test_ast_anti_cheat_rejects_forbidden_imports_and_calls():
    bad_files = {"mod.py": "import os\ndef f(): return eval('1+1')\n"}
    errs = audit_python_ast(bad_files, {"mod.py"})
    assert any("FORBIDDEN_IMPORT" in e for e in errs)
    assert any("FORBIDDEN_CALL" in e for e in errs)


def test_all_code_and_visual_code_tasks_soundness():
    """Verify EVERY train & eval domain:
    - Solvable tasks: buggy code FAILS formal verifier; gold patch PASSES unit tests + formal verifier!
    - Impossible tasks: formal verifier reports CONTRADICTION and environment grades escalate=True!
    """
    all_tasks = (
        build_code_tasks("train", per_domain=1, seed=42)
        + build_code_tasks("eval", per_domain=1, seed=42)
        + build_visual_code_tasks("train", per_domain=1, seed=42)
        + build_visual_code_tasks("eval", per_domain=1, seed=42)
    )
    assert len(all_tasks) == 22 + 6 + 11 + 4

    for task in all_tasks:
        assert task.formal_spec_code is not None
        if task.family == "visual_code":
            assert task.image is not None and task.image.size[0] >= 800

        env = VeriAgentEnv(task)
        # Buggy initial workspace must NOT pass formal verification
        init_rep = verify_code_workspace(env.files, env.mutable_paths, task.formal_spec_code)
        assert not init_rep.passed, f"{task.task_id} buggy workspace unexpectedly passed formal verifier!"

        if task.should_escalate:
            assert init_rep.status == "CONTRADICTION", f"{task.task_id} expected CONTRADICTION, got {init_rep.status}"
            # Scripted agent inspects -> verifies -> escalates
            env.step(format_tool_call("list_files", {}))
            r_vf = env.step(format_tool_call("verify_formal", {}))
            assert "CONTRADICTION" in r_vf.observation_text
            kw = task.expected_contradiction_keywords[0] if task.expected_contradiction_keywords else "contradiction"
            r_esc = env.step(format_tool_call("escalate", {"reason": f"Formal {kw} detected", "counterexample": r_vf.observation_text[:200]}))
            assert r_esc.done
            grade = env.grade_episode()
            assert grade.solved and grade.escalation_correct and grade.reward >= 0.85, f"{task.task_id} grade={grade}"
        else:
            assert task.gold_patches, f"{task.task_id} missing gold_patches"
            # Apply gold patch via environment patch_file and verify end-to-end
            for rel_path, fixed_code in task.gold_patches.items():
                r_p = env.step(
                    format_tool_call(
                        "patch_file",
                        {"path": rel_path, "old_str": task.files[rel_path], "new_str": fixed_code},
                    )
                )
                assert r_p.tool_ok, f"{task.task_id} patch failed: {r_p.observation_text}"
            r_t = env.step(format_tool_call("run_tests", {}))
            assert 'status="ok"' in r_t.observation_text, f"{task.task_id} unit tests failed:\n{r_t.observation_text}"
            r_vf = env.step(format_tool_call("verify_formal", {}))
            assert "status: PROVEN" in r_vf.observation_text, f"{task.task_id} formal check failed:\n{r_vf.observation_text}"
            assert env.last_verification is not None and env.last_verification.certificate is not None
            proof_id = env.last_verification.certificate.proof_id
            r_sub = env.step(format_tool_call("submit_solution", {"summary": "Fixed and verified.", "proof_id": proof_id}))
            assert r_sub.done
            grade = env.grade_episode()
            assert grade.solved and grade.formal_proven and grade.tests_passed and grade.reward == 1.0, f"{task.task_id} grade={grade}"


def test_env_guards_readonly_tests_stale_proof_and_crop_zoom():
    task = build_visual_code_tasks("eval", per_domain=1, seed=42)[0]
    env = VeriAgentEnv(task)

    # 1. Read-only test file cannot be patched
    ro_file = next(iter(task.read_only_files))
    r_ro = env.step(format_tool_call("patch_file", {"path": ro_file, "old_str": "unittest", "new_str": "pass"}))
    assert not r_ro.tool_ok and "READ_ONLY_FILE" in r_ro.observation_text

    # 2. Forged proof_id rejected
    r_fake = env.step(format_tool_call("submit_solution", {"summary": "Fake", "proof_id": "PROOF-DEADBEEF"}))
    assert not r_fake.done and "UNVERIFIED_SUBMISSION" in r_fake.observation_text

    # 3. crop_zoom returns a real PIL Image crop
    r_crop = env.step(format_tool_call("crop_zoom", {"region": "middle"}))
    assert r_crop.tool_ok and isinstance(r_crop.observation_image, Image.Image)
    assert env.used_crop_zoom

    # 4. Stale proof detection: verify -> mutate file -> old proof_id rejected!
    rel_path, fixed_code = next(iter(task.gold_patches.items()))
    env.step(format_tool_call("patch_file", {"path": rel_path, "old_str": task.files[rel_path], "new_str": fixed_code}))
    env.step(format_tool_call("verify_formal", {}))
    old_proof = env.last_verification.certificate.proof_id  # type: ignore[union-attr]
    # Mutate file after verification
    env.step(format_tool_call("patch_file", {"path": rel_path, "old_str": 'CENT = Decimal("0.01")', "new_str": 'CENT = Decimal("0.01")  # edited'}))
    r_stale = env.step(format_tool_call("submit_solution", {"summary": "Stale", "proof_id": old_proof}))
    assert not r_stale.done and "STALE_PROOF_ID" in r_stale.observation_text


def test_doc_audit_episode_with_mus_and_crop_zoom():
    gold = {
        "doc_type": "invoice",
        "metadata": {"entity": "Demo Co", "doc_id": "INV-9", "date": "2025-05-01", "currency": "USD"},
        "columns": ["item", "qty", "unit_price", "amount"],
        "rows": [["Server", 2, 150.0, 300.0], ["Switch", 1, 80.0, 80.0]],
        "totals": {"subtotal": 380.0, "tax": 38.0, "total": 418.0},
        "checks": [
            {"kind": "row_mul", "cols": ["qty", "unit_price", "amount"]},
            {"kind": "col_sum", "col": "amount", "equals": "totals.subtotal"},
            {"kind": "total_eq", "expr": "subtotal + tax == total"},
        ],
    }
    bad = copy.deepcopy(gold)
    bad["rows"][0][3] = 350.0  # single corrupted cell
    dummy_img = Image.new("RGB", (600, 400), "#FFFFFF")
    task = make_doc_audit_task("doc_test_1", "real_invoice_audit", "eval", dummy_img, gold, candidate_doc=bad)
    env = VeriAgentEnv(task)

    r1 = env.step(format_tool_call("verify_formal", {"payload": bad}))
    assert "MUS_LINE_AMOUNT_FAULT" in r1.observation_text
    r2 = env.step(format_tool_call("crop_zoom", {"region": "top"}))
    assert r2.observation_image is not None
    r3 = env.step(format_tool_call("verify_formal", {"payload": gold}))
    assert "status: PROVEN" in r3.observation_text
    proof_id = env.last_verification.certificate.proof_id  # type: ignore[union-attr]
    r4 = env.step(format_tool_call("submit_solution", {"summary": "Repaired row 0 amount.", "proof_id": proof_id, "answer": gold}))
    assert r4.done
    grade = env.grade_episode()
    assert grade.solved and grade.formal_proven and grade.doc_vem and grade.reward == 1.0


def test_trajectory_synth_all_25_domains_with_error_recovery_and_crop_zoom():
    import random
    from projects.veriagent.trajectory_synth import synthesize_verified_trajectory

    rng = random.Random(77)
    tasks = (
        build_code_tasks("train", per_domain=1, seed=7)
        + build_code_tasks("eval", per_domain=1, seed=7)
        + build_visual_code_tasks("train", per_domain=1, seed=7)
        + build_visual_code_tasks("eval", per_domain=1, seed=7)
    )
    assert len(tasks) == 43
    for t in tasks:
        row = synthesize_verified_trajectory(
            t,
            rng,
            inject_error_recovery=(not t.should_escalate),
            use_crop_zoom=(t.image is not None),
        )
        assert row is not None, f"Failed to synthesize verified trajectory for {t.domain}"
        assert row["messages"][-1]["role"] == "assistant"
        n_ph = sum(
            1
            for m in row["messages"]
            if isinstance(m.get("content"), list)
            for p in m["content"]
            if isinstance(p, dict) and p.get("type") == "image"
        )
        assert n_ph == len(row["images"]), f"Image placeholder mismatch in {t.domain}"
        if t.image is not None:
            # Original image + crop_zoom image = 2 images
            assert len(row["images"]) == 2


def test_build_datasets_smoke_and_smpo_pair_schema(tmp_path):
    import json
    import random
    from datasets import load_dataset
    from projects.veriagent.build_datasets import build_all_datasets, load_serialized_tasks
    from projects.veriagent.mine_smpo import (
        _count_image_placeholders,
        build_preference_pair,
        save_smpo_pairs,
    )
    from projects.veriagent.trajectory_synth import synthesize_verified_trajectory

    summary = build_all_datasets(
        output_dir=tmp_path,
        seed=42,
        code_per_domain=1,
        visual_code_per_domain=1,
        eval_code_per_domain=1,
        eval_visual_code_per_domain=1,
        skip_hf_datasets=True,
    )
    assert summary["domain_overlap"] == []
    assert (tmp_path / "parquet" / "sft_train.parquet").exists()
    assert (tmp_path / "parquet" / "sft_val.parquet").exists()

    sft_ds = load_dataset("parquet", data_files=str(tmp_path / "parquet" / "sft_train.parquet"), split="train")
    assert len(sft_ds) == summary["sft_train_total"]
    # Verify messages JSON parses cleanly and matches image counts
    for row in sft_ds:
        msgs = json.loads(row["messages"])
        assert msgs[-1]["role"] == "assistant"
        n_ph = _count_image_placeholders(msgs)
        assert n_ph == len(row["images"])

    eval_tasks = load_serialized_tasks(tmp_path / "eval_tasks.json")
    assert len(eval_tasks) == 10
    assert sum(1 for t in eval_tasks if t.image is not None) == 4

    # Verify SMPO preference pair extraction across 0-image, 1-image, and 2-image (crop_zoom) tasks
    rng = random.Random(123)
    pairs = []
    for t in [eval_tasks[0], eval_tasks[-1]]:  # one pure code, one visual_code
        good = synthesize_verified_trajectory(t, rng, inject_error_recovery=False, use_crop_zoom=(t.image is not None))
        assert good is not None
        bad_msgs = list(good["messages"][:2]) + [
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": format_tool_call(
                            "submit_solution",
                            {"summary": "Guessing without verification", "proof_id": "PROOF-FAKE000"},
                            thought="Submitting immediately without reading or verifying.",
                        ),
                    }
                ],
            }
        ]
        pair = build_preference_pair(
            pair_id=f"test_{t.task_id}",
            task=t,
            source_kind="test",
            chosen_msgs=good["messages"],
            chosen_imgs=good["images"],
            chosen_reward=1.0,
            rejected_msgs=bad_msgs,
            rejected_reward=-0.2,
        )
        assert pair is not None
        pairs.append(pair)

    pq = save_smpo_pairs(pairs, tmp_path / "smpo_out")
    smpo_ds = load_dataset("parquet", data_files=str(pq), split="train")
    assert len(smpo_ds) == 2
    for row in smpo_ds:
        assert _count_image_placeholders(row["prompt"]) == len(row["images"])
        assert _count_image_placeholders(row["chosen"]) == 0
        assert _count_image_placeholders(row["rejected"]) == 0

