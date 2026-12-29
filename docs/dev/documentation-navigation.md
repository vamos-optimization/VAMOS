# Documentation content map

This is the maintained inventory of canonical Markdown pages under `docs/`.
Use it with [Documentation architecture](documentation-architecture.md) when
adding a page or changing navigation. Roles describe the reader's main purpose;
an index inherits the role of the material it routes to. A page can be linked
from several routes while retaining one source and one primary navigation entry.

## Placement rules

- **Tutorial:** follow a worked example or learning path. Beginner setup remains
  under Get Started; algorithm lessons and the examples gallery are in Tutorials.
  Concept lessons that teach multi-objective optimization itself, rather than a
  VAMOS workflow, form the Foundations tab, placed after Developer and ordered
  Basic, Intermediate and Advanced.
- **How-to:** complete a specific operation. The How-to Guides index also links
  directly to relevant sections of tutorials and reference pages.
- **Reference:** look up exact interfaces, capabilities, support, or version
  contracts. Internal implementation APIs stay in Developer. The stability
  policy, known limitations, documentation versions, and every release's notes
  are grouped under Reference → Support & Versions.
- **Development:** contribute, maintain, or validate the project. Roadmap comes
  first; extension guides, contracts, internal APIs, and Maintainers are grouped
  separately. Hosting and repository governance remain contextual links; there
  is no Project tab.

The logo links to the homepage. Each user section opens with an index; the
three homepage journeys lead directly to T01, T02, and T06.

## Page boundaries and editorial decisions

| Material | Decision | Boundary to preserve |
| --- | --- | --- |
| Existing pages | Keep every source path and existing heading/explicit anchor. Move only navigation entries. | Bookmarks and historical releases retain their identity. |
| Algorithm lessons | Move into Tutorials; keep the capability matrix in Reference. | A lesson explains a run; configuration signatures remain generated API content. |
| Algorithm and API maintenance | Regroup under Developer → Maintainers and use explicit maintenance labels. | Readers learning an algorithm should reach its lesson. |
| Examples | Keep as a gallery linked from Tutorials, How-to Guides, and the homepage. | Scripts remain in `examples/`; notebooks remain in `notebooks/`. |
| Quickstart | Keep the complete page and anchors; route focused first-run learning to T01–T03. | Preserve its numbered section anchors and link onward instead of duplicating executable sources. |
| Cookbook | Keep the recipe index now; split selected tasks into dedicated guides as they are developed. | Retain the recipe anchors as routing points when content is extracted. |
| Study and analysis material | Keep the lifecycle and analysis pages; connect T06–T08 and their retained study report. | Keep the synthetic API matrix distinct from actual study observations. |
| Merging pages | No page merge is needed for this navigation change. | Prefer cross-links between complementary tutorial, how-to, and reference roles. |
| Foundations | Concept lessons under their own tab, in three levels: Basic, Intermediate and Advanced. The Intermediate level groups its lessons by algorithm family and ends with the Operators and Benchmarks groups. The path includes an in-depth lesson for every built-in algorithm. Interactive figures live in `docs/javascripts/foundations.js` and `docs/stylesheets/foundations.css`. | Link to the algorithm lessons and study tutorials instead of repeating their workflows. Code in a lesson shows how to use VAMOS through its public interface, never excerpts of its source or internal modules; `tests/docs/test_foundations.py` enforces this and runs every example against its documented output. Keep the figures' algorithms equal to the NumPy kernel they port. |

## Complete page inventory

“Keep” preserves placement; “Regroup” changes a menu position or label only;
“Add” introduces a maintained page. Contextual pages remain published
and reachable through the named parent pages even when absent from the menu.

| Page (relative to `docs/`) | Role | Primary entry or contextual access | Decision |
| --- | --- | --- | --- |
| [algorithms/agemoea.md](../algorithms/agemoea.md) | Tutorial | Tutorials → Algorithms | Add |
| [algorithms/ccmo.md](../algorithms/ccmo.md) | Tutorial | Tutorials → Algorithms | Add |
| [algorithms/cmaes.md](../algorithms/cmaes.md) | Tutorial | Tutorials → Algorithms | Add |
| [algorithms/cmoeams.md](../algorithms/cmoeams.md) | Tutorial | Tutorials → Algorithms | Add |
| [algorithms/cro.md](../algorithms/cro.md) | Tutorial | Tutorials → Algorithms | Add |
| [algorithms/crosl.md](../algorithms/crosl.md) | Tutorial | Tutorials → Algorithms | Add |
| [algorithms/ctaea.md](../algorithms/ctaea.md) | Tutorial | Tutorials → Algorithms | Add |
| [algorithms/de.md](../algorithms/de.md) | Tutorial | Tutorials → Algorithms | Add |
| [algorithms/ga.md](../algorithms/ga.md) | Tutorial | Tutorials → Algorithms | Add |
| [algorithms/gde3.md](../algorithms/gde3.md) | Tutorial | Tutorials → Algorithms | Add |
| [algorithms/ibea.md](../algorithms/ibea.md) | Tutorial | Tutorials → Algorithms | Add |
| [algorithms/ils.md](../algorithms/ils.md) | Tutorial | Tutorials → Algorithms | Add |
| [algorithms/lshade.md](../algorithms/lshade.md) | Tutorial | Tutorials → Algorithms | Add |
| [algorithms/pso.md](../algorithms/pso.md) | Tutorial | Tutorials → Algorithms | Add |
| [algorithms/shade.md](../algorithms/shade.md) | Tutorial | Tutorials → Algorithms | Add |
| [algorithms/paes.md](../algorithms/paes.md) | Tutorial | Tutorials → Algorithms | Add |
| [algorithms/pesa2.md](../algorithms/pesa2.md) | Tutorial | Tutorials → Algorithms | Add |
| [algorithms/pps.md](../algorithms/pps.md) | Tutorial | Tutorials → Algorithms | Add |
| [algorithms/rvea.md](../algorithms/rvea.md) | Tutorial | Tutorials → Algorithms | Add |
| [algorithms/sa.md](../algorithms/sa.md) | Tutorial | Tutorials → Algorithms | Add |
| [algorithms/smpso.md](../algorithms/smpso.md) | Tutorial | Tutorials → Algorithms | Add |
| [algorithms/smsemoa.md](../algorithms/smsemoa.md) | Tutorial | Tutorials → Algorithms | Add |
| [algorithms/spea2.md](../algorithms/spea2.md) | Tutorial | Tutorials → Algorithms | Add |
| [algorithms/tabu.md](../algorithms/tabu.md) | Tutorial | Tutorials → Algorithms | Add |
| [algorithms/top.md](../algorithms/top.md) | Tutorial | Tutorials → Algorithms | Add |
| [algorithms/vns.md](../algorithms/vns.md) | Tutorial | Tutorials → Algorithms | Add |
| [dev/coverage-tutorials.md](coverage-tutorials.md) | Development | Developer → Maintainers | Add |
| [tutorials/controlled-ablation.md](../tutorials/controlled-ablation.md) | Tutorial | Tutorials → Advanced experiments → Controlled Ablation | Add |
| [tutorials/coverage-setup.md](../tutorials/coverage-setup.md) | How-to | Tutorials → Representations and applications → Coverage Setup | Add |
| [tutorials/encodings.md](../tutorials/encodings.md) | Tutorial | Tutorials → Representations and applications → Decision Representations | Add |
| [tutorials/engineering-design.md](../tutorials/engineering-design.md) | Tutorial | Tutorials → Representations and applications → Engineering Design | Add |
| [tutorials/feature-selection.md](../tutorials/feature-selection.md) | Tutorial | Tutorials → Representations and applications → Feature Selection | Add |
| [tutorials/measure-performance.md](../tutorials/measure-performance.md) | Tutorial | Tutorials → Advanced experiments → Measure Backend Performance | Add |
| [tutorials/model-hyperparameters.md](../tutorials/model-hyperparameters.md) | Tutorial | Tutorials → Representations and applications → Model Hyperparameters | Add |
| [tutorials/tuning-experiment.md](../tutorials/tuning-experiment.md) | Tutorial | Tutorials → Advanced experiments → Experimental Algorithm Tuning | Add |
| [algorithms/moead.md](../algorithms/moead.md) | Tutorial | Tutorials → Algorithms → MOEA/D | Regroup |
| [algorithms/nsgaii.md](../algorithms/nsgaii.md) | Tutorial | Tutorials → Algorithms → NSGA-II | Regroup |
| [algorithms/nsgaiii.md](../algorithms/nsgaiii.md) | Tutorial | Tutorials → Algorithms → NSGA-III | Regroup |
| [dev/add_algorithm.md](add_algorithm.md) | Development | Developer → Extending VAMOS → Add an Algorithm | Regroup |
| [dev/add_backend.md](add_backend.md) | Development | Developer → Extending VAMOS → Add a Backend | Regroup |
| [dev/add_metric.md](add_metric.md) | Development | Developer → Extending VAMOS → Add a Metric | Regroup |
| [dev/add_operator.md](add_operator.md) | Development | Developer → Extending VAMOS → Add an Operator | Regroup |
| [dev/add_problem.md](add_problem.md) | Development | Developer → Extending VAMOS → Add a Problem | Regroup |
| [dev/algorithm-documentation.md](algorithm-documentation.md) | Development | Developer → Maintainers → Maintaining Algorithm Tutorials | Regroup |
| [dev/api-documentation.md](api-documentation.md) | Development | Developer → Maintainers → Maintaining API Documentation | Regroup |
| [dev/architecture_health.md](architecture_health.md) | Development | Developer → Maintainers → Architecture Health | Regroup |
| [dev/cli.md](cli.md) | Development | Developer → Extending VAMOS → Change the CLI | Regroup |
| [dev/documentation-architecture.md](documentation-architecture.md) | Development | Developer → Maintainers → Documentation Architecture | Regroup |
| [dev/documentation-delivery.md](documentation-delivery.md) | Development | Developer → Maintainers → Documentation Delivery | Regroup |
| [dev/documentation-navigation.md](documentation-navigation.md) | Development | Developer → Maintainers → Documentation Content Map | Add |
| [dev/fundamental-tutorials.md](fundamental-tutorials.md) | Development | Developer → Maintainers → Maintaining Fundamental Tutorials | Add |
| [dev/maintainers.md](maintainers.md) | Development | Developer → Maintainers → Overview | Add |
| [dev/repository_hygiene.md](repository_hygiene.md) | Development | Developer → Maintainers → Repository Hygiene | Regroup |
| [dev/run_artifact_acceptance_tests.md](run_artifact_acceptance_tests.md) | Development | Developer → Contracts → Run Artifact Acceptance Tests | Regroup |
| [dev/run_artifact_contract.md](run_artifact_contract.md) | Development | Developer → Contracts → Run Artifact Contract | Regroup |
| [dev/run_artifact_examples/README.md](run_artifact_examples/README.md) | Development | Run artifact contract links | Keep; contextual links |
| [dev/run_artifacts_and_replay.md](run_artifacts_and_replay.md) | Development | Developer → Extending VAMOS → Run Artifacts and Replay | Regroup |
| [dev/studies.md](studies.md) | Development | Developer → Extending VAMOS → Change Studies | Regroup |
| [dev/study-tutorials.md](study-tutorials.md) | Development | Developer → Maintainers → Maintaining Study Tutorials | Add |
| [dev/study_manifest_acceptance_tests.md](study_manifest_acceptance_tests.md) | Development | Developer → Contracts → StudyManifest Acceptance | Regroup |
| [dev/study_manifest_contract.md](study_manifest_contract.md) | Development | Developer → Contracts → StudyManifest v1 Contract | Regroup |
| [dev/study_manifest_examples/README.md](study_manifest_examples/README.md) | Development | StudyManifest contract links | Keep; contextual links |
| [dev/study_plan_acceptance_tests.md](study_plan_acceptance_tests.md) | Development | Developer → Contracts → Study Planning Acceptance | Regroup |
| [dev/testing.md](testing.md) | Development | Developer → Maintainers → Testing and Validation | Regroup |
| [dev/typing.md](typing.md) | Development | Developer → Maintainers → Typing Policy | Regroup |
| [examples.md](../examples.md) | Tutorial | Tutorials → Examples Gallery | Regroup |
| [foundations/index.md](../foundations/index.md) | Tutorial | Foundations → Overview | Add |
| [foundations/basic/multi-objective-problems.md](../foundations/basic/multi-objective-problems.md) | Tutorial | Foundations → Basic → Multi-objective Problems | Add |
| [foundations/basic/pareto-dominance.md](../foundations/basic/pareto-dominance.md) | Tutorial | Foundations → Basic → Pareto Dominance | Add |
| [foundations/basic/quality-aspects.md](../foundations/basic/quality-aspects.md) | Tutorial | Foundations → Basic → Quality Aspects | Add |
| [foundations/basic/quality-indicators.md](../foundations/basic/quality-indicators.md) | Tutorial | Foundations → Basic → Quality Indicators | Add |
| [foundations/basic/genetic-algorithms.md](../foundations/basic/genetic-algorithms.md) | Tutorial | Foundations → Basic → Genetic Algorithms | Add |
| [foundations/basic/algorithm-families.md](../foundations/basic/algorithm-families.md) | Tutorial | Foundations → Basic → Families of Algorithms | Add |
| [foundations/intermediate/nsga-ii.md](../foundations/intermediate/nsga-ii.md) | Tutorial | Foundations → Intermediate → Dominance-based → NSGA-II → NSGA-II at a Glance | Add |
| [foundations/intermediate/non-dominated-sorting.md](../foundations/intermediate/non-dominated-sorting.md) | Tutorial | Foundations → Intermediate → Dominance-based → NSGA-II → Non-dominated Sorting | Add |
| [foundations/intermediate/crowding-distance.md](../foundations/intermediate/crowding-distance.md) | Tutorial | Foundations → Intermediate → Dominance-based → NSGA-II → Crowding and Tournaments | Add |
| [foundations/intermediate/elitist-survival.md](../foundations/intermediate/elitist-survival.md) | Tutorial | Foundations → Intermediate → Dominance-based → NSGA-II → Elitist Survival | Add |
| [foundations/intermediate/spea2.md](../foundations/intermediate/spea2.md) | Tutorial | Foundations → Intermediate → Dominance-based → SPEA2 | Add |
| [foundations/intermediate/moead.md](../foundations/intermediate/moead.md) | Tutorial | Foundations → Intermediate → Decomposition-based → MOEA/D | Add |
| [foundations/intermediate/smsemoa.md](../foundations/intermediate/smsemoa.md) | Tutorial | Foundations → Intermediate → Indicator-based → SMS-EMOA | Add |
| [foundations/intermediate/ibea.md](../foundations/intermediate/ibea.md) | Tutorial | Foundations → Intermediate → Indicator-based → IBEA | Add |
| [foundations/intermediate/smpso.md](../foundations/intermediate/smpso.md) | Tutorial | Foundations → Intermediate → Swarm-based → SMPSO | Add |
| [foundations/intermediate/operators/overview.md](../foundations/intermediate/operators/overview.md) | Tutorial | Foundations → Intermediate → Operators → Variation Operators | Add |
| [foundations/intermediate/operators/real-coded.md](../foundations/intermediate/operators/real-coded.md) | Tutorial | Foundations → Intermediate → Operators → Real-coded Operators | Add |
| [foundations/intermediate/operators/real-coded-more.md](../foundations/intermediate/operators/real-coded-more.md) | Tutorial | Foundations → Intermediate → Operators → More Real-coded Operators | Add |
| [foundations/intermediate/operators/binary.md](../foundations/intermediate/operators/binary.md) | Tutorial | Foundations → Intermediate → Operators → Binary Operators | Add |
| [foundations/intermediate/operators/integer.md](../foundations/intermediate/operators/integer.md) | Tutorial | Foundations → Intermediate → Operators → Integer Operators | Add |
| [foundations/intermediate/operators/permutation.md](../foundations/intermediate/operators/permutation.md) | Tutorial | Foundations → Intermediate → Operators → Permutation Operators | Add |
| [foundations/intermediate/operators/mixed.md](../foundations/intermediate/operators/mixed.md) | Tutorial | Foundations → Intermediate → Operators → Mixed Operators | Add |
| [foundations/intermediate/benchmarks/overview.md](../foundations/intermediate/benchmarks/overview.md) | Tutorial | Foundations → Intermediate → Benchmarks → What a Benchmark Tests | Add |
| [foundations/intermediate/benchmarks/continuous.md](../foundations/intermediate/benchmarks/continuous.md) | Tutorial | Foundations → Intermediate → Benchmarks → ZDT, DTLZ and WFG | Add |
| [foundations/intermediate/benchmarks/scalable.md](../foundations/intermediate/benchmarks/scalable.md) | Tutorial | Foundations → Intermediate → Benchmarks → Many Objectives and Variables | Add |
| [foundations/intermediate/benchmarks/constrained.md](../foundations/intermediate/benchmarks/constrained.md) | Tutorial | Foundations → Intermediate → Benchmarks → Constrained Benchmarks | Add |
| [foundations/intermediate/benchmarks/real-world.md](../foundations/intermediate/benchmarks/real-world.md) | Tutorial | Foundations → Intermediate → Benchmarks → Real-world Problems | Add |
| [foundations/intermediate/benchmarks/combinatorial.md](../foundations/intermediate/benchmarks/combinatorial.md) | Tutorial | Foundations → Intermediate → Benchmarks → Binary, Integer, Permutation and Mixed | Add |
| [foundations/advanced/many-objective.md](../foundations/advanced/many-objective.md) | Tutorial | Foundations → Advanced → Many Objectives → Many-objective Optimization | Add |
| [foundations/advanced/reference-directions.md](../foundations/advanced/reference-directions.md) | Tutorial | Foundations → Advanced → Many Objectives → Reference Directions | Add |
| [foundations/advanced/nsga-iii.md](../foundations/advanced/nsga-iii.md) | Tutorial | Foundations → Advanced → Many Objectives → NSGA-III | Add |
| [foundations/advanced/rvea.md](../foundations/advanced/rvea.md) | Tutorial | Foundations → Advanced → Many Objectives → RVEA | Add |
| [foundations/advanced/agemoea.md](../foundations/advanced/agemoea.md) | Tutorial | Foundations → Advanced → Many Objectives → AGE-MOEA | Add |
| [foundations/advanced/visualizing-many-objectives.md](../foundations/advanced/visualizing-many-objectives.md) | Tutorial | Foundations → Advanced → Many Objectives → Visualizing Many Objectives | Add |
| [foundations/advanced/constrained.md](../foundations/advanced/constrained.md) | Tutorial | Foundations → Advanced → Constraints → Constrained Optimization | Add |
| [foundations/advanced/constraint-handling.md](../foundations/advanced/constraint-handling.md) | Tutorial | Foundations → Advanced → Constraints → Constraint Handling | Add |
| [foundations/advanced/ccmo.md](../foundations/advanced/ccmo.md) | Tutorial | Foundations → Advanced → Constraints → CCMO | Add |
| [foundations/advanced/ctaea.md](../foundations/advanced/ctaea.md) | Tutorial | Foundations → Advanced → Constraints → C-TAEA | Add |
| [foundations/advanced/top.md](../foundations/advanced/top.md) | Tutorial | Foundations → Advanced → Constraints → ToP | Add |
| [foundations/advanced/cmoeams.md](../foundations/advanced/cmoeams.md) | Tutorial | Foundations → Advanced → Constraints → CMOEA-MS | Add |
| [foundations/advanced/tuning.md](../foundations/advanced/tuning.md) | Tutorial | Foundations → Advanced → Tuning → Automatic Algorithm Configuration | Add |
| [foundations/advanced/tuning-racing.md](../foundations/advanced/tuning-racing.md) | Tutorial | Foundations → Advanced → Tuning → Racing and irace | Add |
| [foundations/advanced/tuning-model-based.md](../foundations/advanced/tuning-model-based.md) | Tutorial | Foundations → Advanced → Tuning → Model-based Tuning | Add |
| [foundations/advanced/tuning-evolver.md](../foundations/advanced/tuning-evolver.md) | Tutorial | Foundations → Advanced → Tuning → Evolver and Meta-optimization | Add |
| [foundations/advanced/performance-assessment.md](../foundations/advanced/performance-assessment.md) | Tutorial | Foundations → Advanced → Rigorous Comparison | Add |
| [experiment/stopping_and_archive.md](../experiment/stopping_and_archive.md) | Reference | Reference → Stopping & Archive | Keep |
| [guide/ai-assistants.md](../guide/ai-assistants.md) | How-to | How-to Guides → Code with an AI Assistant | Add |
| [guide/cli.md](../guide/cli.md) | How-to | How-to Guides → CLI & Config | Regroup |
| [guide/cookbook.md](../guide/cookbook.md) | How-to | How-to Guides → Cookbook | Regroup |
| [guide/custom-problem.md](../guide/custom-problem.md) | Tutorial | Tutorials → First results → Solve Your Own Problem | Regroup |
| [guide/getting-started.md](../guide/getting-started.md) | Tutorial | Get Started → Overview | Keep |
| [guide/index.md](../guide/index.md) | How-to | How-to Guides → Overview | Add |
| [guide/installation.md](../guide/installation.md) | How-to | Get Started → Installation | Keep |
| [guide/minimal-python.md](../guide/minimal-python.md) | Tutorial | Get Started → Minimal Python Track | Keep |
| [guide/run-artifacts.md](../guide/run-artifacts.md) | How-to | How-to Guides → Run Artifacts & Replay | Regroup |
| [guide/single-objective.md](../guide/single-objective.md) | How-to | How-to Guides → Optimize One Objective | Add |
| [guide/studies.md](../guide/studies.md) | Tutorial | Tutorials → From study to report → Study Lifecycle Guide | Regroup |
| [guide/studio.md](../guide/studio.md) | How-to | How-to Guides → Experimental → VAMOS Studio | Regroup |
| [guide/troubleshooting.md](../guide/troubleshooting.md) | How-to | How-to Guides → Troubleshooting | Regroup |
| [guide/understanding-results.md](../guide/understanding-results.md) | Tutorial | Tutorials → First results → Understanding Results | Regroup |
| [guide/zero_to_hero.md](../guide/zero_to_hero.md) | Tutorial | Get Started → Quickstart | Keep |
| [index.md](../index.md) | Tutorial | Logo; homepage | Regroup; logo entry |
| [project/documentation-versioning.md](../project/documentation-versioning.md) | Reference | Reference → Support & Versions → Documentation Versions | Regroup |
| [project/hosting.md](../project/hosting.md) | Development | Maintainers overview; Documentation Delivery | Keep; contextual links |
| [project/known-limitations.md](../project/known-limitations.md) | Reference | Reference → Support & Versions → Known Limitations | Regroup |
| [project/migrating-to-2.0.md](../project/migrating-to-2.0.md) | Reference | Reference → Support & Versions → Migrating to VAMOS 2.0 | Add |
| [project/release-notes-1.0.0.md](../project/release-notes-1.0.0.md) | Reference | Reference → Support & Versions → Release Notes → VAMOS 1.0.0 | Regroup |
| [project/release-notes-1.0.1.md](../project/release-notes-1.0.1.md) | Reference | Reference → Support & Versions → Release Notes → VAMOS 1.0.1 | Regroup |
| [project/release-notes-1.0.2.md](../project/release-notes-1.0.2.md) | Reference | Reference → Support & Versions → Release Notes → VAMOS 1.0.2 | Regroup |
| [project/release-notes-1.1.0.md](../project/release-notes-1.1.0.md) | Reference | Reference → Support & Versions → Release Notes → VAMOS 1.1.0 | Regroup |
| [project/release-notes-1.2.0.md](../project/release-notes-1.2.0.md) | Reference | Reference → Support & Versions → Release Notes → VAMOS 1.2.0 | Regroup |
| [project/release-notes-1.2.1.md](../project/release-notes-1.2.1.md) | Reference | Reference → Support & Versions → Release Notes → VAMOS 1.2.1 | Regroup |
| [project/release-notes-1.3.0.md](../project/release-notes-1.3.0.md) | Reference | Reference → Support & Versions → Release Notes → VAMOS 1.3.0 | Regroup |
| [project/release-notes-1.4.0.md](../project/release-notes-1.4.0.md) | Reference | Reference → Support & Versions → Release Notes → VAMOS 1.4.0 | Regroup |
| [project/release-notes-2.0.0.md](../project/release-notes-2.0.0.md) | Reference | Reference → Support & Versions → Release Notes → VAMOS 2.0.0 | Regroup |
| [project/release-notes-1.6.0.md](../project/release-notes-1.6.0.md) | Reference | Reference → Support & Versions → Release Notes → VAMOS 1.6.0 | Regroup |
| [project/release-notes-1.5.3.md](../project/release-notes-1.5.3.md) | Reference | Reference → Support & Versions → Release Notes → VAMOS 1.5.3 | Regroup |
| [project/release-notes-1.5.2.md](../project/release-notes-1.5.2.md) | Reference | Reference → Support & Versions → Release Notes → VAMOS 1.5.2 | Regroup |
| [project/release-notes-1.5.1.md](../project/release-notes-1.5.1.md) | Reference | Reference → Support & Versions → Release Notes → VAMOS 1.5.1 | Regroup |
| [project/release-notes-1.5.0.md](../project/release-notes-1.5.0.md) | Reference | Reference → Support & Versions → Release Notes → VAMOS 1.5.0 | Regroup |
| [project/repository-governance.md](../project/repository-governance.md) | Development | Homepage; Maintainers overview | Keep; contextual links |
| [project/stability-and-versioning.md](../project/stability-and-versioning.md) | Reference | Reference → Support & Versions → Stability and Versioning | Regroup |
| [reference/algorithms.md](../reference/algorithms.md) | Reference | Reference → Algorithms & Backends | Regroup |
| [reference/api/algorithms/agemoea.md](../reference/api/algorithms/agemoea.md) | Reference | Reference → API Reference → Algorithm configuration → AGE-MOEA | Keep |
| [reference/api/algorithms/ccmo.md](../reference/api/algorithms/ccmo.md) | Reference | Reference → API Reference → Algorithm configuration → CCMO | Add |
| [reference/api/algorithms/cmaes.md](../reference/api/algorithms/cmaes.md) | Reference | Reference → API Reference → Algorithm configuration → CMA-ES | Add |
| [reference/api/algorithms/cmoeams.md](../reference/api/algorithms/cmoeams.md) | Reference | Reference → API Reference → Algorithm configuration → CMOEA-MS | Add |
| [reference/api/algorithms/cro.md](../reference/api/algorithms/cro.md) | Reference | Reference → API Reference → Algorithm configuration → CRO | Add |
| [reference/api/algorithms/crosl.md](../reference/api/algorithms/crosl.md) | Reference | Reference → API Reference → Algorithm configuration → CRO-SL | Add |
| [reference/api/algorithms/ctaea.md](../reference/api/algorithms/ctaea.md) | Reference | Reference → API Reference → Algorithm configuration → C-TAEA | Add |
| [reference/api/algorithms/de.md](../reference/api/algorithms/de.md) | Reference | Reference → API Reference → Algorithm configuration → DE | Add |
| [reference/api/algorithms/ga.md](../reference/api/algorithms/ga.md) | Reference | Reference → API Reference → Algorithm configuration → GA | Add |
| [reference/api/algorithms/gde3.md](../reference/api/algorithms/gde3.md) | Reference | Reference → API Reference → Algorithm configuration → GDE3 | Add |
| [reference/api/algorithms/ibea.md](../reference/api/algorithms/ibea.md) | Reference | Reference → API Reference → Algorithm configuration → IBEA | Keep |
| [reference/api/algorithms/ils.md](../reference/api/algorithms/ils.md) | Reference | Reference → API Reference → Algorithm configuration → ILS | Add |
| [reference/api/algorithms/lshade.md](../reference/api/algorithms/lshade.md) | Reference | Reference → API Reference → Algorithm configuration → L-SHADE | Add |
| [reference/api/algorithms/pso.md](../reference/api/algorithms/pso.md) | Reference | Reference → API Reference → Algorithm configuration → PSO | Add |
| [reference/api/algorithms/shade.md](../reference/api/algorithms/shade.md) | Reference | Reference → API Reference → Algorithm configuration → SHADE | Add |
| [reference/api/algorithms/paes.md](../reference/api/algorithms/paes.md) | Reference | Reference → API Reference → Algorithm configuration → PAES | Add |
| [reference/api/algorithms/pesa2.md](../reference/api/algorithms/pesa2.md) | Reference | Reference → API Reference → Algorithm configuration → PESA-II | Add |
| [reference/api/algorithms/pps.md](../reference/api/algorithms/pps.md) | Reference | Reference → API Reference → Algorithm configuration → PPS | Add |
| [reference/api/algorithms/index.md](../reference/api/algorithms/index.md) | Reference | Reference → API Reference → Algorithm configuration → Overview | Keep |
| [reference/api/algorithms/moead.md](../reference/api/algorithms/moead.md) | Reference | Reference → API Reference → Algorithm configuration → MOEA/D | Keep |
| [reference/api/algorithms/nsgaii.md](../reference/api/algorithms/nsgaii.md) | Reference | Reference → API Reference → Algorithm configuration → NSGA-II | Keep |
| [reference/api/algorithms/nsgaiii.md](../reference/api/algorithms/nsgaiii.md) | Reference | Reference → API Reference → Algorithm configuration → NSGA-III | Keep |
| [reference/api/algorithms/rvea.md](../reference/api/algorithms/rvea.md) | Reference | Reference → API Reference → Algorithm configuration → RVEA | Keep |
| [reference/api/algorithms/sa.md](../reference/api/algorithms/sa.md) | Reference | Reference → API Reference → Algorithm configuration → SA | Add |
| [reference/api/algorithms/smpso.md](../reference/api/algorithms/smpso.md) | Reference | Reference → API Reference → Algorithm configuration → SMPSO | Keep |
| [reference/api/algorithms/smsemoa.md](../reference/api/algorithms/smsemoa.md) | Reference | Reference → API Reference → Algorithm configuration → SMS-EMOA | Keep |
| [reference/api/algorithms/spea2.md](../reference/api/algorithms/spea2.md) | Reference | Reference → API Reference → Algorithm configuration → SPEA2 | Keep |
| [reference/api/algorithms/tabu.md](../reference/api/algorithms/tabu.md) | Reference | Reference → API Reference → Algorithm configuration → Tabu search | Add |
| [reference/api/algorithms/top.md](../reference/api/algorithms/top.md) | Reference | Reference → API Reference → Algorithm configuration → ToP | Add |
| [reference/api/algorithms/vns.md](../reference/api/algorithms/vns.md) | Reference | Reference → API Reference → Algorithm configuration → VNS | Add |
| [reference/api/discovery.md](../reference/api/discovery.md) | Reference | Reference → API Reference → Discovery | Keep |
| [reference/api/experimental/diagnostics.md](../reference/api/experimental/diagnostics.md) | Reference | Reference → API Reference → Experimental APIs → Diagnostics | Keep |
| [reference/api/experimental/parameter-spaces.md](../reference/api/experimental/parameter-spaces.md) | Reference | Reference → API Reference → Experimental APIs → Parameter spaces | Keep |
| [reference/api/experimental/tuning.md](../reference/api/experimental/tuning.md) | Reference | Reference → API Reference → Experimental APIs → Tuning and racing | Keep |
| [reference/api/internal/constraints.md](../reference/api/internal/constraints.md) | Development | Developer → Internal API → Constraint implementation | Keep |
| [reference/api/internal/generic-configuration.md](../reference/api/internal/generic-configuration.md) | Development | Developer → Internal API → Generic configuration | Keep |
| [reference/api/internal/problem-types.md](../reference/api/internal/problem-types.md) | Development | Developer → Internal API → Problem adapters and encodings | Keep |
| [reference/api/optimization.md](../reference/api/optimization.md) | Reference | Reference → API Reference → Optimization | Keep |
| [reference/api/problem-definition.md](../reference/api/problem-definition.md) | Reference | Reference → API Reference → Problem definition | Keep |
| [reference/api/results.md](../reference/api/results.md) | Reference | Reference → API Reference → Results | Keep |
| [reference/api/run-models.md](../reference/api/run-models.md) | Reference | Reference → API Reference → Run artifacts → Stored runs and reports | Keep |
| [reference/api/runs.md](../reference/api/runs.md) | Reference | Reference → API Reference → Run artifacts → Save, load, and replay | Keep |
| [reference/api/studies.md](../reference/api/studies.md) | Reference | Reference → API Reference → Durable studies → Lifecycle | Keep |
| [reference/api/study-models.md](../reference/api/study-models.md) | Reference | Reference → API Reference → Durable studies → Limits and reports | Keep |
| [reference/api/study-specification.md](../reference/api/study-specification.md) | Reference | Reference → API Reference → Durable studies → Specification and planning | Keep |
| [reference/api_reference.md](../reference/api_reference.md) | Reference | Reference → API Reference → Overview | Keep |
| [reference/constraints.md](../reference/constraints.md) | Reference | Reference → Constraints | Keep |
| [reference/index.md](../reference/index.md) | Reference | Reference → Overview | Add |
| [reference/problems.md](../reference/problems.md) | Reference | Reference → Problems | Keep |
| [release_smoke.md](../release_smoke.md) | Development | Developer → Maintainers → Release Verification | Regroup |
| [roadmap.md](../roadmap.md) | Development | Developer → Roadmap | Keep |
| [scaling/dask.md](../scaling/dask.md) | How-to | How-to Guides → Experimental → Scaling with Dask | Regroup |
| [topics/analysis.md](../topics/analysis.md) | How-to | How-to Guides → Experimental → Analysis & Visualization | Regroup |
| [topics/extending.md](../topics/extending.md) | Development | Developer → Extending VAMOS → Overview | Regroup |
| [topics/plugin_guide.md](../topics/plugin_guide.md) | Development | Developer → Extending VAMOS → Plugin Guide | Regroup |
| [topics/tuning.md](../topics/tuning.md) | How-to | How-to Guides → Experimental → Hyperparameter Tuning | Regroup |
| [tutorials/index.md](../tutorials/index.md) | Tutorial | Tutorials → Overview | Add |
| [tutorials/recorded-study-report.md](../tutorials/recorded-study-report.md) | Tutorial | Tutorials → From study to report → Recorded Study Report | Add |
| [tutorials/setup.md](../tutorials/setup.md) | How-to | Tutorials → Tutorial Setup | Add |
| [tutorials/study-setup.md](../tutorials/study-setup.md) | How-to | Tutorials → From study to report → Study Setup | Add |
| [tutorials/t01-first-result.md](../tutorials/t01-first-result.md) | Tutorial | Tutorials → First results → T01. Your First Result | Add |
| [tutorials/t02-constrained-problem.md](../tutorials/t02-constrained-problem.md) | Tutorial | Tutorials → First results → T02. Your Constrained Problem | Add |
| [tutorials/t03-pareto-decision.md](../tutorials/t03-pareto-decision.md) | Tutorial | Tutorials → First results → T03. From Pareto Set to Decision | Add |
| [tutorials/t06-fair-study.md](../tutorials/t06-fair-study.md) | Tutorial | Tutorials → From study to report → T06. A Fair Comparative Study | Add |
| [tutorials/t07-quality-and-budget.md](../tutorials/t07-quality-and-budget.md) | Tutorial | Tutorials → From study to report → T07. Quality and Budget | Add |
| [tutorials/t08-study-report.md](../tutorials/t08-study-report.md) | Tutorial | Tutorials → From study to report → T08. From Results to Report | Add |
