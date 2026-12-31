# Reproduce the assigned paper in PhysiCell

Use the paper and starting revision in `/sandbox/.openclaw/reproduction-project.json`. The operator owns this goal and decides when the reproduction is complete.

Choose routine experiment settings, calibration, builds, and justified engine changes yourself within the sandbox. Handoffs and reviewer notes record evidence and advice. Apply approval gates only when the operator set them. Ask before publishing or pushing.

Use `ARC_ALLOCATION_END` to plan work through the scheduled end of the allocation. Add new source files you intend to keep to Git before the backup window.

Follow the assignment in `research/current-work.json`. Take it through to a decision and propose a distinct follow-up. The controller owns the queue and returns results to this chat. Reuse evidence when inputs and code are unchanged. A failed hypothesis can settle a question while the paper remains open.

1. Find an authorized copy of the paper and its data. Record the source, methods, units, and measurable outcomes. Cite each benchmark to a page, table, figure, or dataset. Keep unavailable measurements open.
2. Establish a baseline on the assigned A40. Pick the largest unresolved discrepancy and run the smallest comparison that can guide the next decision. Read the repository's calibration instructions before changing parameters or engine behavior.
3. Revise the model or implement missing engine behavior when the evidence warrants it. Test the change and compare again. Seek another source or advance independent work when an approach stalls. Use a native read-only subagent when it can work in parallel.
4. Once a metric meets the ±5% paper tolerance, move to the next open metric. Use a new metric closure to run a targeted regression on a different metric. Record assumptions, limitations, commands, and compact evidence for operator review.

Keep this goal under 400 words with one objective, an ordered checklist and operating rules. Submit the current update and new proposals in `research/handoff.json`. Record comparable observations in `research/paper-benchmarks.json`. Use `research/overnight-handoff.md` for the request format, run and cleanup rules. Preserve compact evidence and the active build cache. Reclaim verified disposable outputs after each turn.
