# Recover workspace disk space

Check space on the node-local workspace filesystem. Preserve the source tree,
latest compiler cache, running jobs, and compact evidence. Remove obsolete
builds and raw output that has been reduced and recorded. Keep raw output only
when a named pending analysis still needs it. Remove disposable copies even if
space has already returned.

Write a small `research/handoff.json` with `disk_recovery` set to `continue`
if more cleanup can make progress, or `exhausted` with the remaining files and
reason if nothing else can be reclaimed.
