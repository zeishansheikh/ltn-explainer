# AGENTS.md

PROJECT: Implement the Logic Tensor Networks paper (arXiv 2012.13635) in Python/PyTorch, with a Streamlit UI that explains every query.
READ FIRST, EVERY SESSION: PLAN.md, SPEC.md, AGENTS.md, DECISIONS.md.

1. Use PyTorch only (no TensorFlow, no ltn / LTNtorch packages). Do not copy code from the official LTN repository or any other LTN implementation. Write everything from SPEC.md and the paper.
2. SPEC.md is the source of truth for formulas and hyperparameters. If SPEC.md and paper/ltn.pdf disagree, the PDF wins. Log every disagreement, assumption and deviation in DECISIONS.md (date, what, why).
3. Never edit or weaken a test to make it pass. If a test seems wrong, stop and explain why, with evidence from the PDF.
4. Work one prompt at a time. Do not start the next milestone. When done, print a "GATE REPORT": what was built, commands to verify, test output, open questions.
5. Fix random seeds (python, numpy, torch) in every experiment; log the seed in the results file.
6. Every public function has type hints and a short docstring that cites the SPEC section or paper equation.
7. Keep code simple and readable. Prefer clarity over cleverness. Student must be able to explain it.
8. After each milestone, write docs/explain_<module>.md: what the module does, why, how the formulas map to lines of code, a tiny worked example, and 3 likely viva questions with answers.
9. If something in the task is ambiguous, ask ONE concise question or pick the most reasonable option, log it in DECISIONS.md, and continue.
10. Training code must run with trace disabled (trace=None); tracing is for queries only.
11. Save results as JSON/CSV and plots as PNG under results/; save model weights under checkpoints/.
12. Commit after each milestone with a clear message.
