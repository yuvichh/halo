"""Task generators for VeriAgent: code bug-fixing, visual-spec code fixing, and real doc audit."""

from projects.veriagent.tasks.code_tasks import (
    EVAL_CODE_DOMAINS,
    TRAIN_CODE_DOMAINS,
    build_code_tasks,
)
from projects.veriagent.tasks.visual_code_tasks import (
    EVAL_VISUAL_CODE_DOMAINS,
    TRAIN_VISUAL_CODE_DOMAINS,
    build_visual_code_tasks,
)

__all__ = [
    "EVAL_CODE_DOMAINS",
    "EVAL_VISUAL_CODE_DOMAINS",
    "TRAIN_CODE_DOMAINS",
    "TRAIN_VISUAL_CODE_DOMAINS",
    "build_code_tasks",
    "build_visual_code_tasks",
]
