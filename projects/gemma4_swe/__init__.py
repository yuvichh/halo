"""Gemma4-26B-A4B-SWE: 3-Stage Nanbeige4.3-Inspired Agentic Post-Training on Halo.

Stage 1: Multi-Harness Execution-Grounded Native-Tool + Native-Thinking SFT
         (nvidia/Open-SWE-Traces v2.0 + open-r1/codeforces-cots solutions_py)
Stage 2: Capability-Aware Privileged On-Policy Distillation (Halo SDPG Reverse-KL)
         (critical error-recovery / edit turns + gold reference patches & editorials)
Stage 3: Execution-Verified Complexity-Aware DAPO RL (Halo Offline GRPO, KL-free)
         (PrimeIntellect/verifiable-coding-problems + KodCode-V1 hard)
"""
