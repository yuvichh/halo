"""VeriAgent: Formally-Verified Multimodal Coding & Document Agent on Gemma 4 E2B + Halo."""

from projects.veriagent.formal_verifier import (
    ProofCertificate,
    VerificationReport,
    verify_code_workspace,
    verify_document_payload,
)
from projects.veriagent.protocol import (
    AGENT_SYSTEM_PROMPT,
    TOOL_SPECS,
    ParsedToolCall,
    format_tool_call,
    format_tool_response,
    parse_tool_call,
)

__all__ = [
    "AGENT_SYSTEM_PROMPT",
    "TOOL_SPECS",
    "ParsedToolCall",
    "ProofCertificate",
    "VerificationReport",
    "format_tool_call",
    "format_tool_response",
    "parse_tool_call",
    "verify_code_workspace",
    "verify_document_payload",
]
