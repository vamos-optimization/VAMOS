# Migrating to VAMOS 2.0

**Development after 1.6.0:** VAMOS 2.0 removes the names and fields that the 1.x releases announced for
removal and changes some defaults. This page lists every change that can stop a VAMOS 1.x program or change
its results, and what to write instead.

Runs and studies saved by any 1.x release keep loading. `load_run`, `verify_run`, `load_study`,
`vamos results inspect`, `vamos results verify` and `vamos study inspect` read them as before. Repeating a run
exactly, or resuming a study, still needs the VAMOS version that made it.
