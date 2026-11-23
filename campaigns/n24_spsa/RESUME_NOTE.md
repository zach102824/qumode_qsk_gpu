# N24 production paused at user request

The user explicitly stopped BFGS on November 19, 2026 and may return to resume it. Do not restart automatically; wait for their request.

- SPSA: all 30 instances, both Nov3/QAOA, L=1..6 complete (360 cells).
- BFGS: 5 full instances (seeds 831124000..831124004).
- Sixth instance, seed 831124005: 11/12 comparison cells complete. QAOA L=6 is unfinished.
- Saved BFGS: 71 complete comparison packs and 1145 individual starts. Verify actual sealed receipts before resuming.
- The latest runner was campaigns/n24_spsa/resume_gpu0.py, physical GPU0 only. Its PID 20991 was terminated and confirmed absent.
- Both original campaign sources and manifests are unchanged. The resume script reuses intact cells and individual starts across attempts, preserving prior GPU0 and GPU1 results.
- Existing status files were marked stopped with reason user requested stop BFGS.
- Outputs: runs/N24_spsa_dual/, runs/N24_bfgs_dual/; recovery status: runs/N24_gpu0_resume/status.json.
- To resume when requested, inspect GPU availability and source/core bindings, then launch .venv/bin/python campaigns/n24_spsa/resume_gpu0.py detached with a fresh log. It skips completed SPSA cells, then resumes BFGS using intact saved starts. Do not rerun completed work or overwrite completed results.
- For aggregation, results span original and attempt-gpu0-* directories; use per-cell completion receipts across attempts. resume_complete.json identifies split-attempt completion. Require matched seeds for circuit comparisons; report mean +/- SEM and counts.
