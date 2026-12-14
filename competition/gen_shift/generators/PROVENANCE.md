# Generator provenance (skill 1, spec_tz.md)

- A: claude-opus-5-5 (model ID from the generation transcript) (Claude Code `claude -p --model opus`, subscription; tools not explicitly disabled, non-interactive); raw A_opus.md sha256 707ccfc3154bd844dd8b5127ca2feccc00f4a64b325d9f7659894eaaa7a3e28f; 1 code blocks, longest saved (763 lines); 2026-12-12
- B: gpt-6.1-sol (model ID from the generation log) via `codex exec -s read-only` (subscription; read-only sandbox, could run commands); raw B_gpt.md sha256 cfeff8609b5148516799a00383c0d06712eee35a04182d26f3aad32df1462702; 1 code blocks, longest saved (519 lines); 2026-12-12
- C: deepseek-ai/DeepSeek-V4-Pro-0813 (Nebius API, temperature 0.6, no tools); raw C_deepseek.md sha256 71871c97019d0778ed230ee0fac0870a952000c54141d2aa4ccdf900b0ea1fe7; 1 code blocks, longest saved (461 lines); 2026-12-12
- H: moonshotai/Kimi-K3.1-Pro (Nebius API, temperature 0.6, no tools) -- HELD-OUT; raw H_kimi.md sha256 fe47efc922261f94a0321074055f24a721f94d50f4e4644dcc327f0a73268302; 1 code blocks, longest saved (573 lines); 2026-12-12
- validate.py harness fixed 2026-12-12 (-I dropped PYTHONHASHSEED; now -s -P); all four: 300/300 agree with reference, deterministic, seed 1
- C v1 (sha above) fails section 6 (no-slot 49.0% at generate(2000,2)) and is deterministic only with PYTHONHASHSEED fixed; kept as generators/C_v1_rejected.py. Compliance repair per plan.md Addendum 3 (aggregate facts only; message generators/raw/C_repair_msg.txt), same model, multi-turn; reply C_repair_deepseek.md sha256 de43f2338a259189a7b7a4ab512be8bc87828c29bb83232d191f8f06006c159b; 1 code blocks, longest saved as C.py. 2026-12-12
- H: 2 of 2000 items at seed 2 rejected by validate.py as bad_prompt (participants not introduced in problem order); dropped, not repaired.

- 2026-12-12 (Crux f9d1d80f): not in manifest ec337512 but recorded before training: matrix.py c18f1253b3f5a376cf0f9699e9e037fe8aedadcbf27ab588e1f58e9aa732ac1c, run_pilot.sh cbc585f0167cc16ac0198b100e1f44c4509632445a0fa7fac448350b73430af5
