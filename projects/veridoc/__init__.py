"""VeriDoc-Gemma4: Program-verified multimodal document and sheet extraction."""

from projects.veridoc.metrics import EvalScore, score_extraction
from projects.veridoc.schema import (
    EXTRACTION_PROMPT,
    REPAIR_PROMPT_TEMPLATE,
    VeriDocExtraction,
    canonical_json,
    extract_json_block,
    parse_extraction,
)
from projects.veridoc.verifier import VerificationResult, verify_extraction

__all__ = [
    "EXTRACTION_PROMPT",
    "REPAIR_PROMPT_TEMPLATE",
    "EvalScore",
    "VeriDocExtraction",
    "VerificationResult",
    "canonical_json",
    "extract_json_block",
    "parse_extraction",
    "score_extraction",
    "verify_extraction",
]
