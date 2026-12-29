---
description: Look up VAMOS public APIs, algorithms, backends, problem support, constraints, and stability commitments.
search:
  boost: 2
---

# Reference

Look up the supported inputs, outputs, capabilities, and contracts. If you are
learning a workflow, begin with [Tutorials](../tutorials/index.md); if you need
instructions for one operation, use [How-to Guides](../guide/index.md).

## Choose a reference

| Question | Reference |
| --- | --- |
| Which function or model should I use? | [API reference](api_reference.md), organized by optimization, problems, results, run artifacts, and studies. |
| Which algorithm supports my encoding, constraints, or backend? | [Algorithms & Backends](algorithms.md), including the capability matrix. |
| Which configuration fields does an algorithm expose? | [Algorithm configuration](api/algorithms/index.md). |
| Which built-in problems, dimensions, and reference fronts are available? | [Problems catalog](problems.md). |
| How are constraint violations represented and compared? | [Constraints](constraints.md). |
| How do stopping rules and external archives interact with a run? | [Stopping & Archive](../experiment/stopping_and_archive.md). |

## Check support and version

- [Stability and versioning](../project/stability-and-versioning.md) defines **Stable**, **Experimental**, and **Internal** surfaces.
- [Known limitations](../project/known-limitations.md) records the current support boundaries.
- [Migrating to VAMOS 2.0](../project/migrating-to-2.0.md) lists what a VAMOS 1.x program has to change.
- [Documentation versions and archive](../project/documentation-versioning.md) explains current documentation and immutable release snapshots.
- [2.0.0 release notes](../project/release-notes-2.0.0.md) describe the current release; [1.6.0 notes](../project/release-notes-1.6.0.md), [1.5.3 notes](../project/release-notes-1.5.3.md), [1.5.2 notes](../project/release-notes-1.5.2.md), [1.5.1 notes](../project/release-notes-1.5.1.md), [1.5.0 notes](../project/release-notes-1.5.0.md), [1.4.0 notes](../project/release-notes-1.4.0.md), [1.3.0 notes](../project/release-notes-1.3.0.md), [1.2.1 notes](../project/release-notes-1.2.1.md), [1.2.0 notes](../project/release-notes-1.2.0.md), [1.1.0 notes](../project/release-notes-1.1.0.md), [1.0.2 notes](../project/release-notes-1.0.2.md), [1.0.1 notes](../project/release-notes-1.0.1.md) and [1.0.0 notes](../project/release-notes-1.0.0.md) retain earlier release context.

Contributor implementation contracts and internal APIs are grouped under
**Developer**. Use [Extending VAMOS](../topics/extending.md) to find the owning
guide before changing an implementation.
