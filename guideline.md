# SCARCITYLAB — Complete Product & Engineering Build Specification

**Product:** ScarcityLab  
**Category:** Synthetic data experimentation and validation sandbox  
**Project context:** Semester V Minor Project, CSE – Data Science, Acropolis Institute of Technology & Research, 2026–2027  
**Primary platform:** Web application  
**Primary scope:** Tabular binary-classification experiments under controlled data scarcity  
**Existing stack to preserve:** Python, Starlette, Uvicorn, React 19, TypeScript, Vite, Three.js, GSAP, SDV, scikit-learn, XGBoost, SHAP, pytest

---

# 0. Instructions to the implementation agent

You are acting as a senior product engineer, full-stack architect, UX engineer, and applied machine-learning engineer. Your task is to turn the existing ScarcityLab repository into a complete, working product.

## Non-negotiable implementation rules

1. **Inspect the existing repository before changing anything.** Read the project structure, current frontend routes, backend endpoints, data pipeline, tests, package configuration, and documentation. Identify what already works. Do not assume the supplied architecture description is perfectly current.
2. **Preserve working research code.** Do not rewrite or delete the existing generators, evaluation modules, or tests merely to make the architecture look cleaner. Refactor only when necessary, with regression tests.
3. **Build a working product, not a mockup.** Every visible primary control must perform a real action. Do not leave decorative buttons, fake progress bars, hardcoded results, placeholder charts, or nonfunctional navigation.
4. **Do not fabricate experimental results.** Results must come from an actual pipeline execution or from explicitly labelled, reproducible demo fixtures. Never present demo fixtures as a live experiment.
5. **Do not claim synthetic data is “safe” or anonymous based only on exact-match and DCR checks.** Use qualified privacy-risk language. Do not imply formal differential-privacy guarantees unless a correctly implemented and accounted DP mechanism is actually present.
6. **Do not leak the final test set.** The final test set must not be used to fit preprocessing, generators, select configurations, tune thresholds, or generate recommendations.
7. **Do not make the project a generic AutoML platform.** Its central job is to help users determine whether synthetic tabular data is useful under limited labelled-data conditions.
8. **Keep the product focused.** The first production-quality release supports tabular binary classification. Do not add image, text, time-series, regression, multiclass, model deployment, or LLM-chat features in this release.
9. **Use the existing stack wherever practical.** Do not introduce a new framework, service, queue, database, or UI library without first checking whether the repository already has an equivalent and explaining why the addition is necessary.
10. **Deliver incrementally.** Implement and test complete vertical slices. Do not stop after generating a plan, component gallery, landing page, or frontend shell.
11. **Do not break existing commands.** Preserve and document the current development and test commands, or provide clear replacements.
12. **At completion, report honestly:** what works, what is incomplete, how to run it, which tests passed, and any known limitations.

## Required execution approach

- Phase A: repository audit and implementation plan.
- Phase B: domain model and persistence.
- Phase C: complete dataset workflow.
- Phase D: complete experiment-design and execution workflow.
- Phase E: results, comparisons, recommendation logic, and exports.
- Phase F: product polish, security, accessibility, tests, and documentation.

Before modifying code, produce a concise repository audit in the working notes. Then implement. Do not ask the user to approve every small implementation decision. Choose sensible defaults consistent with this specification.

---

# 1. Product vision

## 1.1 One-sentence definition

**ScarcityLab is a scientific playground for synthetic tabular data where every generated dataset must prove its usefulness.**

## 1.2 Product promise

Bring a small labelled dataset. Simulate having even less data. Generate synthetic alternatives. Train models on real-only and real-plus-synthetic data. Compare the results on unseen real records. Inspect statistical fidelity and privacy-risk diagnostics. Leave with an evidence-backed recommendation and a reproducible report.

## 1.3 The problem

Applied ML practitioners and student researchers often have too few labelled records to train a useful classifier. Synthetic data generation appears to offer a solution, but generating artificial rows does not establish that those rows:

- preserve the patterns that matter in the real population;
- improve downstream model performance on unseen real records;
- remain useful across random splits and model choices;
- avoid introducing artefacts, invalid values, or misleading correlations; or
- present an acceptable privacy risk.

Users need a controlled environment to test these questions rather than blindly trusting a generator or looking at distribution plots alone.

## 1.4 The product's central question

**Given the labelled data currently available, should I augment it with synthetic data, which approach should I use, and what evidence supports that decision?**

## 1.5 The three evaluation dimensions

1. **Predictive utility:** Does synthetic augmentation improve a downstream model when evaluated on real, unseen records?
2. **Statistical fidelity and data quality:** Does the generated data preserve relevant feature distributions, relationships, and domain constraints without producing invalid or implausible records?
3. **Privacy-risk diagnostics:** Do empirical tests reveal exact replication, unusually close records, or other signals of memorisation or disclosure risk?

These dimensions must be presented separately. Strong utility does not prove fidelity. Strong fidelity does not prove utility. Passing empirical privacy diagnostics does not prove privacy.

## 1.6 Target user

Primary user: an applied ML engineer, data-science student, or researcher who:

- has a labelled tabular dataset;
- wants to train a binary classifier;
- has limited labelled examples or class imbalance;
- is considering synthetic data augmentation;
- needs to compare methods and explain the decision to a reviewer, mentor, or team.

## 1.7 Product principles

- Evidence before claims.
- Real held-out evaluation before recommendations.
- Reproducibility over one-off scores.
- Show uncertainty, not just point estimates.
- Explain trade-offs, not just rankings.
- Make “do not augment” a valid successful outcome.
- Separate original records from generated records at all times.
- Make the product understandable to a capable ML practitioner without requiring them to read the source code.

## 1.8 Non-goals for the first release

Do not build:

- a general-purpose AutoML platform;
- a generic notebook or SQL workbench;
- a data warehouse or ETL platform;
- a synthetic-data marketplace;
- a general chatbot;
- an LLM-generated recommendation engine;
- production model hosting or online inference;
- support for every data modality;
- formal compliance certification;
- a multi-tenant enterprise permission system unless already present and working.

---

# 2. Product information architecture

## 2.1 Main application areas

Use a persistent application shell with a left sidebar and a content workspace.

1. **Overview** — project activity, datasets, recent experiments, and the primary “New experiment” action.
2. **Datasets** — upload, inspect, version, and manage tabular datasets.
3. **Experiments** — create, configure, execute, and revisit experiments.
4. **Results Lab** — compare experimental outcomes and explore utility, fidelity, privacy diagnostics, and explainability.
5. **Reports** — view and export reproducible reports.
6. **Settings** — workspace preferences, execution configuration, and data-retention options.

A public-facing landing page is separate from the authenticated or working application. The landing page explains the product and opens the workspace. Keep the workbench free of marketing animations.

## 2.2 Product hierarchy

Use the following domain hierarchy:

- **Workspace:** top-level container for one user's work.
- **Project:** a research question or prediction task.
- **Dataset:** a logical dataset identity.
- **Dataset version:** an immutable snapshot of an uploaded/registered file and its schema.
- **Experiment:** an immutable experimental design/configuration referencing a dataset version.
- **Experiment run:** one execution of an experiment with a specific run seed and software environment.
- **Run result:** metrics and diagnostics for one scarcity/generator/ratio/classifier combination.
- **Artifact:** generated CSV, figure, report, logs, or metadata file.

A project may have multiple dataset versions and experiments. An experiment may have multiple runs. A run must record the complete configuration needed to reproduce it.

## 2.3 Navigation and routes

Suggested routes; adapt to the current router if one exists:

- `/` — landing page.
- `/app` — overview.
- `/app/projects/:projectId` — project overview.
- `/app/datasets` — dataset library.
- `/app/datasets/:datasetId` — dataset details.
- `/app/datasets/:datasetId/versions/:versionId` — immutable dataset version explorer.
- `/app/experiments` — experiment list.
- `/app/experiments/new` — experiment wizard.
- `/app/experiments/:experimentId` — experiment overview and configuration.
- `/app/runs/:runId` — execution monitor or completed run.
- `/app/results/:runId` — Results Lab.
- `/app/reports` — report library.
- `/app/settings` — settings.

If the existing app uses hash routing, preserve it unless there is a compelling reason to migrate. Deep links must work after refresh.

---

# 3. Core user journey

The main workflow must be coherent from beginning to end:

1. User opens ScarcityLab and enters the workspace.
2. User creates a project or opens an existing one.
3. User uploads a CSV or selects a built-in sample dataset.
4. ScarcityLab profiles the dataset and identifies possible issues.
5. User reviews the schema, PII warnings, and prediction target.
6. User creates an experiment and selects scarcity levels, generators, ratios, classifiers, metrics, and repetitions.
7. ScarcityLab validates the configuration and explains the evaluation protocol.
8. User launches the experiment.
9. User sees genuine execution progress, logs, and job-level status.
10. User opens the Results Lab when the run completes.
11. User compares real-only versus augmented model performance and explores trade-offs.
12. ScarcityLab produces a deterministic, evidence-linked recommendation.
13. User inspects generated records and distributions.
14. User exports selected synthetic data and a reproducible report.

The core workflow must work with the built-in `credit_g` and `breast_cancer` datasets without needing a manual CSV upload.

---

# 4. Screen specifications

# 4.1 Landing page

## Purpose

Explain the problem and product in a few seconds, then let users enter the workspace.

## Hero copy

Eyebrow: `SYNTHETIC DATA EXPERIMENTATION LAB`

Headline: **Can synthetic data actually make your model better?**

Supporting text: `Don't assume. Experiment. Compare synthetic generation methods under controlled data scarcity, validate their effect on real-world prediction, and inspect the trade-offs before using generated records.`

Primary CTA: `Explore the Lab`  
Secondary CTA: `View research`

Closing product line: `Make synthetic data prove its value.`

## Sections

1. Hero with subtle, restrained data-manifold visualization.
2. Problem: limited labelled data and uncertainty about synthetic data.
3. Workflow: bring data → design experiment → generate → validate → decide.
4. Three evaluation dimensions: utility, fidelity/quality, privacy diagnostics.
5. Research findings using only verified benchmark results, clearly labelled with dataset and experiment context.
6. Product preview linking into the actual working application.
7. Footer with project context, documentation, and repository link if configured.

## Rules

- Do not let Three.js or GSAP block access to the workspace.
- Respect `prefers-reduced-motion`.
- Provide a static fallback if WebGL is unavailable.
- Keep the workbench interface separate from the animated landing page.

# 4.2 Workspace overview

## Purpose

Help the user understand what exists and continue their work.

## Layout

Header: `Workspace / Overview`  
Title: `Your experiments, under one roof.`  
Primary CTA: `New experiment`

Summary metrics:

- Projects
- Datasets
- Completed experiments
- Currently running experiments

Recent experiments table/cards:

- experiment name;
- project;
- dataset and dataset version;
- target column;
- scarcity levels;
- generators;
- classifier set;
- status;
- last run timestamp;
- action to open results/configuration.

Recent datasets section:

- dataset name;
- row and column count;
- target status;
- last modified/uploaded date;
- profiling state.

Empty state must explain the first step and show a working CTA. Do not show fake counts.

# 4.3 Dataset library and upload

## Supported input for release 1

- CSV files only.
- UTF-8 and common UTF-8-with-BOM input.
- Configurable file-size and row/column limits.
- Clear validation errors for unsupported encodings, malformed rows, empty files, and unsupported types.

Do not silently coerce a badly malformed dataset. Report what was detected and what the user can do.

## Upload flow

1. Drag-and-drop or file picker.
2. Upload progress based on actual bytes transferred.
3. Backend validation and profiling.
4. Dataset summary and schema inference.
5. User confirms or adjusts column types and roles.
6. User chooses or confirms the target column for a classification experiment.
7. Persist as a new immutable dataset version.

Built-in sample datasets:

- `credit_g` — 1,000 rows, mixed tabular features, binary target.
- `breast_cancer` — 569 rows, numeric features, binary target.

Display the sample's source, licence/usage note where known, and a brief description. Do not imply these examples represent every tabular problem.

# 4.4 Dataset Explorer

## Purpose

Let users understand and prepare a dataset before they create an experiment.

## Page header

`Datasets / [Dataset name]`  
Title: dataset name  
Metadata: row count, column count, file size, version, upload date, profiling state.

## Required tabs

### A. Overview

Show:

- total rows and columns;
- numeric, categorical, boolean, datetime, and unknown columns;
- missing cell percentage;
- duplicate row count/rate;
- target class counts and imbalance ratio when a target is selected;
- constant and near-constant columns;
- high-cardinality columns;
- likely identifier columns.

### B. Schema

Table columns:

- feature name;
- inferred type;
- confirmed type;
- missing percentage;
- unique count;
- example values, safely sampled;
- role: feature / target / identifier / exclude;
- PII signal, if any.

Allow editing of confirmed data type and column role. Persist the user's confirmed schema separately from the inferred schema.

### C. Distributions

- numeric feature histograms and summary statistics;
- categorical frequency charts;
- missingness visualization;
- target class distribution;
- feature correlation/association overview.

Use sampled or aggregated chart data for large datasets. Display the sample/aggregation method when applicable.

### D. Data quality

Show:

- missingness;
- duplicate records;
- invalid numeric values;
- constant columns;
- outlier diagnostics;
- rare categorical levels;
- type-inference uncertainty.

Outlier flags are diagnostic, not automatic deletion instructions.

### E. PII Shield

Detect possible:

- email addresses;
- phone numbers;
- government/tax identifiers using configurable country-aware patterns where feasible;
- names and addresses using heuristics, with explicit false-positive warnings;
- IPv4 addresses;
- high-cardinality IDs and likely record identifiers.

Each finding must include column, detection reason, confidence/severity, and recommended action.

Actions:

- Keep (with explicit acknowledgement when flagged);
- exclude from modelling/generation;
- drop from the sanitized working copy;
- pseudonymise only when an appropriate keyed method is configured and the user understands the implications.

**Important:** plain SHA-256 of emails/phone numbers is not anonymisation and can be vulnerable to dictionary attacks. Prefer dropping unnecessary identifiers. If keyed HMAC pseudonymisation is implemented, keep the secret outside the database and logs, document that the result is still pseudonymous, and do not describe it as anonymous. Never silently remove columns.

PII scanning must happen before data is sent to a generator. Do not expose raw PII values in logs, error messages, telemetry, or report summaries.

# 4.5 Experiment Designer

## Purpose

Create a controlled, reproducible experiment without overwhelming the user.

Use a guided wizard with a persistent configuration summary and clear validation.

### Step 1: Define the task

Fields:

- experiment name;
- project;
- dataset version;
- target column;
- positive class;
- task type (release 1: binary classification only);
- columns excluded from modelling/generation;
- optional experiment description/hypothesis.

The positive class must be explicit. Do not assume lexical ordering determines the positive label.

### Step 2: Configure scarcity

Default scarcity levels:

- 10%
- 25%
- 50%
- 75%

Allow users to select one or more levels and optionally add custom percentages between sensible bounds.

Define scarcity percentage precisely in the UI and report: it is the percentage of the **development training partition** available to the model/generator for that scarcity condition, not a percentage of the entire uploaded CSV and not a percentage of the final test set.

### Step 3: Select generation methods

Include:

1. Gaussian Copula — statistical baseline.
2. CTGAN — conditional tabular GAN.
3. TVAE — tabular variational autoencoder.
4. SMOTE — conventional neighbour-based oversampling baseline, not a generative model in the same sense as the SDV models.

Each generator has an information popover with a short explanation, expected trade-offs, supported column types, known limitations, and configuration parameters actually implemented.

Do not display generator-specific settings that are not wired to the backend.

### Step 4: Configure augmentation

Default ratios:

- 0.5x
- 1.0x
- 2.0x

Define the ratio unambiguously as **number of synthetic rows requested relative to the number of real rows in the scarcity training subset**. Example: for 80 real training rows, 1.0x requests approximately 80 synthetic rows.

For minority-class-only generation, explain that the target class distribution is controlled separately. Do not ambiguously apply both a global row ratio and class balancing without showing the resulting requested row counts.

Provide a toggle or explicit mode:

- preserve learned class distribution;
- generate/oversample minority class toward a user-selected target distribution, default 50/50 only when the user enables it.

The interface must display the expected real and synthetic counts per class before launch.

### Step 5: Select downstream classifiers

Release 1:

- Logistic Regression;
- Random Forest;
- XGBoost.

Show only supported parameters and use sensible defaults. Allow advanced configuration behind an expandable section.

### Step 6: Evaluation settings

Required:

- repeated run count / random seeds;
- validation protocol;
- primary metric;
- secondary metrics;
- classification threshold policy;
- optional subgroup/fairness evaluation only if the user explicitly selects a subgroup column and sufficient sample sizes exist.

Default primary metric: F1 for the explicitly selected positive class. Secondary: precision, recall, accuracy, ROC-AUC, and PR-AUC/average precision where mathematically valid.

Use the same threshold policy across compared models. If threshold tuning is enabled, tune it using validation data only and record it.

### Step 7: Review and launch

Show a full execution matrix before launch:

- scarcity levels;
- generator methods;
- ratios;
- classifiers;
- real-only baselines;
- repetition count;
- expected model/generator executions;
- data-split protocol;
- resource warning if the execution count is high.

Calculate the execution count accurately. Real-only baselines should not be multiplied by synthetic ratios. Clearly show which combinations are skipped/not applicable.

Require user confirmation before launching a large run. Provide a cancel option.

# 4.6 Experiment execution center

## Purpose

Show genuine, persisted execution state and useful logs.

## Layout

- experiment title and status;
- overall progress based on completed jobs / total jobs;
- current stage;
- elapsed time;
- completed, running, queued, failed, and cancelled job counts;
- job tree grouped by scarcity level;
- live structured log stream;
- ability to inspect an individual job;
- cancel experiment/run action;
- retry failed job when safe and supported.

Suggested stages:

1. validating dataset and configuration;
2. creating split plan;
3. fitting generator/preprocessing on training subset;
4. generating synthetic records;
5. validating generated records;
6. fitting downstream classifiers;
7. evaluating validation metrics;
8. computing fidelity and privacy diagnostics;
9. aggregating repeated runs;
10. persisting results and artifacts.

Progress must come from actual backend job state. Do not simulate progress with a timer.

### Execution reliability

- Persist job state so refreshing the browser does not lose status.
- Persist logs with timestamps and severity.
- Capture traceback details for developers but show users a safe, actionable error message.
- Handle browser disconnects without cancelling a job.
- Make cancellation cooperative and safe.
- Prevent duplicate launches from double-clicks/idempotency keys.
- Clean up temporary files on success, failure, or cancellation.
- Do not execute long GPU/CPU model training directly in an HTTP request handler.
- Use the simplest reliable worker architecture compatible with the repository. If there is no existing worker, use a persistent job table plus a separate worker process or a robust subprocess worker. Avoid adding Redis/Celery unless deployment scale actually requires it.

# 4.7 Results Lab

## Purpose

Turn experimental output into an understandable, evidence-backed decision.

The Results Lab is the main product differentiator. It must be the strongest, most polished working screen.

### Header and summary

Show:

- experiment name;
- dataset/version;
- run ID;
- completion date;
- protocol and repetitions;
- primary metric;
- status of results validation.

Show a short automatic summary generated deterministically from metrics, with links to the supporting results. Do not use an LLM to invent an explanation.

### A. Data Scarcity Curve

Primary visualization.

- X-axis: percentage of available real training data (scarcity level).
- Y-axis: selected metric, default F1.
- Series: real-only baseline and each selected generator/augmentation strategy.
- Show means across repetitions.
- Show confidence intervals or standard-deviation bands, labelled clearly.
- Allow filtering by classifier, generator, ratio, and metric.
- Tooltips show exact values, sample count, and uncertainty.
- Include a reference line for the full-development-data real-only baseline where evaluated.
- Never connect missing conditions with misleading interpolated lines.

The chart should answer: at what data availability levels does synthetic augmentation help, hurt, or make little difference?

### B. Performance comparison

Table columns:

- scarcity level;
- classifier;
- generator;
- synthetic ratio;
- real-only metric;
- augmented metric;
- absolute delta;
- relative percentage change only when meaningful;
- mean and uncertainty across repeats;
- sample/run count.

Allow sorting, filtering, and exporting the table.

### C. Generator comparison

Compare strategies across utility, fidelity, runtime, and diagnostics. Avoid inventing a single universal winner score. Allow the user to choose which dimension to prioritise.

### D. Trade-off explorer

Scatter plot:

- X-axis: selected statistical fidelity error (lower is better; label the metric);
- Y-axis: predictive utility improvement (higher is better);
- each point: one generator/ratio/scarcity/classifier combination.

Explain Pareto-efficient points in plain language. The plot must be based on actual result rows and must not compare incompatible scales without normalisation or clear labelling.

### E. Evaluation tabs

#### Utility

- accuracy;
- precision;
- recall;
- F1;
- ROC-AUC;
- PR-AUC/average precision;
- confusion matrix;
- optional threshold information;
- delta from real-only baseline.

Use the selected positive class. Handle undefined metrics correctly (display “not available” with a reason rather than silently outputting zero).

#### Fidelity

- numeric feature KS statistic;
- normalised Wasserstein distance;
- categorical Total Variation Distance;
- Jensen–Shannon distance for appropriate distributions;
- numeric correlation-matrix error;
- appropriate categorical/mixed-feature association checks where implemented;
- per-column detail and aggregate summaries.

Show the comparison reference clearly (validation real data for iterative analysis; never the sealed final test set during configuration selection). State the direction of improvement and limitations for every metric.

Do not average fundamentally different metrics into a single “fidelity score” unless a transparent, validated aggregation method is defined. Prefer a dashboard of complementary measures.

#### Data quality

- invalid/out-of-range row rate;
- duplicate synthetic row rate;
- exact match rate against training rows;
- type/schema validity;
- user-defined domain constraints;
- missing-value rate;
- impossible or suspicious values.

#### Privacy-risk diagnostics

- exact training match rate;
- nearest-neighbour distance from synthetic to training;
- nearest-neighbour distance from synthetic to held-out/reference records;
- documented DCR calculation and reference-set size;
- membership-inference evaluation only if a defensible implementation and baseline are added;
- explicit limitations and threat model.

Do not display “SAFE TO USE” as a privacy certification. Allowed wording:

- `No major issue detected by the implemented checks`;
- `Potential privacy concern`;
- `Insufficient evidence`.

Keep privacy-risk diagnostics separate from utility recommendations.

#### Explainability

- SHAP global feature importance for supported models;
- compare real-only and augmented models;
- show whether important features changed in rank or magnitude;
- explain that feature importance similarity is not proof of model correctness or fairness.

### F. Recommendation engine

Create a deterministic rule-based recommendation engine. It must reference the experiment's actual result IDs and show why it reached the conclusion.

Possible utility recommendations:

- `PROMISING`: observed improvement is practically meaningful and consistent across repeated validation runs, with uncertainty supporting a positive effect and no critical data-quality failure.
- `CAUTION`: improvement is small, uncertain, inconsistent across repeats, or has material trade-offs.
- `DO NOT AUGMENT`: real-only training performs as well or better, or augmentation causes a meaningful degradation.
- `INSUFFICIENT EVIDENCE`: too few valid runs, missing metrics, or unreliable evaluation.

These are evidence labels, not universal truths. Put thresholds in documented configuration and show them to the user. Do not claim statistical significance unless a suitable statistical test or interval supports the claim.

Use separate verdicts for:

1. predictive utility;
2. data quality/fidelity;
3. privacy-risk diagnostics.

Never let a good utility score override a privacy warning.

### G. Explain the conclusion

Example structure:

`At 10% data availability, strategy X improved mean validation F1 by Y compared with the real-only baseline across N repeated runs. At 75% availability, the same strategy did not improve performance. Statistical fidelity was [summary]. The implemented privacy checks found [summary], which is not a formal privacy guarantee. Recommended next step: [specific action].`

All values must be bound to real computed metrics.

# 4.8 Synthetic Data Explorer

## Purpose

Allow users to inspect and export the generated data while making its synthetic origin unmistakable.

## Views

- Real training subset;
- Synthetic dataset;
- Combined training dataset.

Do not provide access to the sealed final test rows in the normal explorer.

## Features

- paginated, virtualised table;
- column filters and sorting;
- record count and schema summary;
- clear `REAL` / `SYNTHETIC` / `COMBINED` provenance labels;
- distribution overlay for a selected feature;
- categorical frequency comparison;
- correlation/association comparison where supported;
- export selected synthetic CSV;
- export combined training dataset;
- download metadata/configuration sidecar.

Each export must include or link to:

- source dataset version;
- generator and version;
- generator configuration;
- random seed;
- scarcity level;
- synthetic ratio;
- class-balancing mode;
- creation timestamp;
- evaluation run ID;
- known limitations and diagnostic status.

Never label a synthetic CSV “anonymous” or “privacy-safe” by default.

# 4.9 Reports

Generate a printable HTML report and downloadable PDF if the existing project has a reliable PDF solution. If PDF generation introduces instability, ship the complete printable HTML report first and make PDF a clearly labelled optional capability.

Report sections:

1. Cover / experiment identity.
2. Executive summary and research question.
3. Dataset profile and dataset version identifier.
4. Preprocessing and split methodology.
5. Scarcity simulation design.
6. Generator methods and exact configurations.
7. Classifiers and parameters.
8. Repetition/seeds and software versions.
9. Predictive utility results and uncertainty.
10. Statistical fidelity results.
11. Data-quality results.
12. Privacy-risk diagnostics and limitations.
13. Explainability findings.
14. Recommendation and evidence references.
15. Limitations and reproducibility instructions.

Report must distinguish development/validation results from final-test confirmation. Do not expose raw personal records in reports.

# 4.10 Settings

Release 1 settings:

- theme: system / light / dark;
- default chart metric;
- default run repetitions;
- maximum upload size;
- artifact/data retention information;
- clear stored datasets and experiment artifacts;
- application and package version information.

If authentication is not already present, support a local single-user workspace rather than inventing an insecure pseudo-auth system. Architect the data model so authentication can be added later.

---

# 5. Scientific and ML methodology requirements

This section is critical. Correct methodology is more important than visual polish.

# 5.1 Dataset split protocol

The final test set is strictly held out.

Recommended first-release protocol:

1. Create a stratified development/final-test split from the uploaded dataset, for example 80% development and 20% final test. Persist the split seed and row identifiers internally. Never expose test records through the normal UI.
2. Within the development partition, create repeated stratified train/validation splits (or repeated stratified cross-validation if implemented correctly).
3. For each scarcity level and repetition, sample the specified proportion from that repetition's training partition, stratified by target class.
4. Fit the synthetic generator using only that scarcity training subset.
5. Fit any generation-specific preprocessing only on that same training subset.
6. Generate synthetic rows from the fitted generator.
7. Fit downstream classifier preprocessing on real training rows only, then transform real training rows, generated rows, and validation rows using that fitted transformer.
8. Train the real-only model on the real scarcity subset.
9. Train the augmented model on real scarcity rows plus the generated rows.
10. Evaluate both models on the same untouched real validation fold.
11. Use validation results to select generator, augmentation ratio, classifier settings, and thresholds.
12. After selection is locked, optionally run a final confirmation: refit the selected strategy on the allowed development data and evaluate once on the sealed final test set. Keep this separate from iterative validation results.

Do not use the final test set for:

- fitting an imputer, scaler, encoder, generator, or model;
- selecting the best generator or ratio;
- choosing features or thresholds;
- deciding which results to show as the “winner”;
- tuning recommendation thresholds.

If the current implementation cannot implement the full protocol immediately, expose the exact current protocol in the UI and label it honestly. Do not claim a validation/final-test separation that is not implemented.

## 5.2 Preprocessing and generator data representation

Do not blindly apply one-hot encoding and StandardScaler to every column before every generator.

- SDV tabular synthesizers should receive a suitable raw/tabular representation with inferred/confirmed metadata and valid types, unless a documented generator wrapper requires a transformed input.
- Keep generation preprocessing separate from classifier preprocessing.
- Fit all transformations on the scarcity training subset only.
- For downstream classifiers, use a reusable `ColumnTransformer`/pipeline where appropriate: numerical imputation/scaling and categorical imputation/encoding.
- Transform real training rows, synthetic rows, and validation rows consistently using the transformer fitted on real training rows only.
- Record feature order, categories, missing-value policy, and transformer version.
- Never fit an encoder on the union of training and validation/test data.

## 5.3 Scarcity and synthetic ratio semantics

Document the exact formula in code and UI.

If `n_real` is the number of real rows in one scarcity training subset and `r` is the selected ratio:

`n_synthetic_requested = round(r * n_real)`

For minority-only balancing, compute the desired class counts explicitly and show how those counts interact with the requested ratio. Do not silently generate more rows than the selected ratio implies.

For SMOTE, explain that it creates interpolated minority examples based on neighbours and is an oversampling baseline, not a full joint-distribution synthesizer. Respect the requirement `k_neighbors < minority_sample_count`; if it cannot be satisfied, skip the condition with a clear reason rather than crashing the whole experiment.

## 5.4 Baselines

For every scarcity level, classifier, and repetition, run a real-only baseline using the exact same real training subset and evaluation fold as the augmented strategy.

Also consider a full-development-real-data baseline for context. Label it separately; do not confuse it with the scarcity-specific baseline.

## 5.5 Classification metrics

For binary classification, use the explicitly selected positive class.

- Accuracy
- Precision
- Recall
- F1
- ROC-AUC when probabilities/scores are available and both classes are present
- PR-AUC / average precision when valid
- Confusion matrix

Store raw counts and denominators as well as metric values. Use a consistent classification threshold. If threshold tuning is supported, tune only on validation data and record the selected threshold.

## 5.6 Repeated runs and uncertainty

A single seed is not sufficient for strong conclusions.

- Allow a configurable number of repetitions.
- Use deterministic per-run seeds derived from a recorded master seed.
- Report number of successful and failed repetitions.
- Report mean and standard deviation at minimum.
- Prefer bootstrap confidence intervals or another defensible uncertainty method for metric deltas.
- Do not silently omit failed runs from the report; show failure counts and explain aggregation rules.

The product must not describe a result as robust if it is based on one run.

## 5.7 Fidelity

Compare synthetic rows with an appropriate real reference set, normally the validation real fold during iterative evaluation.

Use metrics suited to feature type:

- numeric univariate: KS, Wasserstein;
- categorical univariate: total variation distance, Jensen–Shannon distance where appropriate;
- numerical relationships: correlation-matrix errors;
- categorical/mixed relationships: an association metric suitable to the variable types, if implemented.

Show per-feature results. State that marginal similarity does not guarantee preservation of multivariate relationships. State that a lower distance is generally better for distance-based fidelity metrics, but explain metric-specific caveats.

Do not compare fidelity numbers computed on different reference sets without making that explicit.

## 5.8 Data quality

Validate:

- schema and data types;
- null/missingness behaviour;
- impossible or out-of-range values where constraints exist;
- duplicate generated records;
- exact matches against training records;
- domain constraints supplied by the user.

Zero invalid values is a result for the tested checks, not proof that every generated row is semantically valid.

## 5.9 Privacy-risk diagnostics

At minimum:

- exact training-record match rate;
- synthetic-to-training nearest-neighbour distance;
- synthetic-to-reference/test nearest-neighbour distance, only in a final audit context and with explicit protocol;
- documented DCR definition, preprocessing, distance metric, and reference sizes.

Be careful with the DCR train/test ratio. It can be affected by dataset size, density, and representation. If the implementation uses a ratio, name numerator/denominator clearly, explain interpretation, and avoid universal cut-offs. Use matched-size reference samples or an equivalent control where appropriate.

Potential future extension (not required for first release): membership inference or attribute inference evaluation with clearly stated threat model and attack baseline.

No differential privacy is implied by the current architecture. If DP is added in the future, implement a recognised mechanism, privacy accountant, epsilon/delta reporting, and configuration disclosure. Do not label hashing as differential privacy.

## 5.10 Explainability

Use SHAP where supported and practical. Store:

- explainer type;
- model identity;
- background/reference sample details;
- feature importance values;
- preprocessing/feature mapping.

Compare real-only and augmented models with the same feature mapping. Explain that SHAP differences describe model behaviour, not causality, validity, fairness, or privacy.

---

# 6. Recommendation logic

Implement deterministic, testable rules in a standalone module, not in frontend components and not as free-form LLM output.

Inputs:

- selected primary metric;
- real-only and augmented validation results;
- repeat-level metric deltas;
- uncertainty/confidence interval;
- sample/run counts;
- quality diagnostics;
- fidelity diagnostics;
- privacy-risk diagnostics;
- user-configured practical improvement threshold, if available.

Outputs must be separate:

1. **Utility verdict** — PROMISING / CAUTION / DO NOT AUGMENT / INSUFFICIENT EVIDENCE.
2. **Data-quality/fidelity status** — ACCEPTABLE FOR TESTED CHECKS / REVIEW REQUIRED / INSUFFICIENT EVIDENCE.
3. **Privacy-risk status** — NO MAJOR ISSUE DETECTED BY IMPLEMENTED CHECKS / POTENTIAL PRIVACY CONCERN / INSUFFICIENT EVIDENCE.
4. **Recommended strategy** — exact generator, ratio, scarcity condition, classifier, and supporting run IDs, if supported by evidence.

Rules:

- A positive mean delta with a wide interval spanning zero should normally be CAUTION, not PROMISING.
- Meaningful negative delta should lead to DO NOT AUGMENT for that condition.
- Too few successful repetitions should produce INSUFFICIENT EVIDENCE.
- Any critical schema/quality failure blocks a positive recommendation.
- A privacy concern must remain visible even if utility is excellent.
- Never describe a strategy as universally best. Scope the recommendation to the dataset, task, scarcity range, classifier, and evaluation protocol tested.

Every recommendation must include “Why this recommendation?” with links to the exact result rows and thresholds used.

---

# 7. Visual design system

## 7.1 Design direction

**Scientific Editorial:** a calm, premium research instrument. The app should feel precise and thoughtful, not like a generic admin dashboard or a neon sci-fi control panel.

The landing page may use a restrained abstract data-manifold visual. The workbench should prioritise readability, speed, density control, and analytical clarity.

## 7.2 Suggested design tokens

### Light theme

- App background: `#F4F5F1`
- Surface: `#FFFFFF`
- Primary text: `#17212B`
- Secondary text: `#697780`
- Border: `#DFE5E1`
- Primary accent: `#00876C`
- Warning: `#D18A00`
- Danger: `#C44E52`
- Information: `#287CA5`

### Dark theme

- App background: `#111820`
- Surface: `#18232C`
- Elevated surface: `#202D35`
- Primary text: `#F4F5F2`
- Secondary text: `#A6B0B9`
- Border: `#34414C`
- Primary accent: `#80D9B3`

Use accessible contrast in both themes. Use semantic tokens rather than hardcoding colours throughout components.

## 7.3 Typography

- Use Geist or Inter if already installed; otherwise use the existing bundled font system.
- Use clear hierarchy: page title, section title, card title, body, helper text.
- Use tabular numerals for metric values and timestamps.
- Avoid oversized dashboard headings that consume useful analytical space.

## 7.4 Charts

- Use the Okabe–Ito palette or another colourblind-safe categorical palette.
- Never rely on colour alone; use line styles, labels, or markers.
- Label axes, units, selected metric, and comparison population.
- Include useful tooltips and legends.
- Show uncertainty bands when available.
- Provide empty, loading, error, and insufficient-data states.

## 7.5 Motion

- Subtle page transitions and chart entrance effects only.
- No perpetual ambient animations in the workbench.
- Respect reduced-motion settings.
- Avoid using GSAP for interactions that can be implemented simply with CSS or React.

## 7.6 Responsive behaviour

- Desktop is the primary analytical experience.
- Tablet must support all main workflows with sensible reflow.
- Mobile should allow dataset overview, run monitoring, and report viewing; complex experiment matrices may become a stacked layout.
- Tables should scroll or virtualise without breaking the page.

## 7.7 Accessibility

- Keyboard-accessible navigation and controls.
- Visible focus styles.
- Labels for all inputs.
- Accessible dialog and menu behaviour.
- Sufficient contrast.
- Screen-reader descriptions for charts or equivalent data tables.
- No status communicated only by colour.

---

# 8. Technical architecture

Preserve the existing architecture where sound:

- Frontend: React 19 + TypeScript + Vite.
- Backend: Python + Starlette + Uvicorn.
- ML pipeline: existing `src/` modules.
- Generators: existing SDV Gaussian Copula, CTGAN, TVAE, and SMOTE implementation.
- Models: Logistic Regression, Random Forest, XGBoost.
- Evaluation: existing utility, fidelity, privacy, and explainability modules.

## 8.1 Backend module boundaries

Keep HTTP handlers thin. Move business logic into services.

Suggested backend organisation (adapt to existing repository):

```text
backend/
  server.py                 # Starlette app and routing
  routes/
    datasets.py
    projects.py
    experiments.py
    runs.py
    results.py
    artifacts.py
    reports.py
  services/
    dataset_service.py
    profiling_service.py
    pii_service.py
    experiment_service.py
    execution_service.py
    recommendation_service.py
    report_service.py
  persistence/
    models.py
    repository.py
    database.py
  workers/
    experiment_worker.py
  schemas/
    datasets.py
    experiments.py
    results.py
src/
  preprocessing.py
  generators.py
  models.py
  evaluate_utility.py
  evaluate_fidelity.py
  evaluate_privacy.py
  explainability.py
  pii_scanner.py
```

Do not duplicate the ML pipeline inside API route handlers.

## 8.2 Persistence

If persistence does not already exist, introduce a small relational database suitable for the current deployment:

- SQLite for local development/demo;
- keep schema and repository code compatible with PostgreSQL for a future hosted deployment.

Use migrations if a migration framework is already present; otherwise add a simple, documented migration approach. Do not store large CSV contents or model binaries directly in relational rows. Store artifact paths and metadata; use a controlled artifact directory.

Minimum entities:

- `Project`
- `Dataset`
- `DatasetVersion`
- `Experiment`
- `ExperimentRun`
- `RunJob` or `RunTask`
- `MetricResult`
- `DiagnosticResult`
- `Artifact`
- `RunEvent` / structured log

Every entity needs stable IDs, created/updated timestamps, and foreign-key relationships. Add dataset version hashes and experiment configuration hashes where useful.

## 8.3 Artifact storage

- Keep uploads and generated artifacts outside the public static directory.
- Use server-generated safe filenames and paths.
- Prevent path traversal.
- Expose downloads through validated API routes.
- Store MIME type, size, checksum, and provenance metadata.
- Provide deletion and retention behaviour.

## 8.4 Job execution

Heavy generator fitting and model training must run outside the request/response cycle.

Use a persistent job record with states:

`QUEUED → RUNNING → COMPLETED | FAILED | CANCELLED`

Store stage, progress counters, timestamps, logs, and error metadata. Use idempotent launch handling. On backend restart, reconcile interrupted jobs to an explicit recoverable/failed state rather than leaving them “running” forever.

## 8.5 Frontend architecture

Suggested structure:

```text
web/src/
  app/
    App.tsx
    router.tsx
    providers/
  components/
    layout/
    navigation/
    data-display/
    charts/
    forms/
    feedback/
  features/
    overview/
    projects/
    datasets/
    experiments/
    execution/
    results/
    synthetic-explorer/
    reports/
    settings/
  lib/
    api.ts
    types.ts
    formatters.ts
    validation.ts
  styles/
    tokens.css
    themes.css
```

Use shared typed API clients. Centralise error handling, loading states, and query invalidation. If a server-state library already exists, use it; otherwise inspect the current data-fetching strategy before adding one.

Do not put API logic, business rules, chart transformations, and UI rendering into one giant page component.

---

# 9. API contract

Adapt existing endpoints instead of breaking them. Preserve backward compatibility where practical.

Recommended API surface:

## Health and metadata

- `GET /api/health`
- `GET /api/version`

## Projects

- `GET /api/projects`
- `POST /api/projects`
- `GET /api/projects/{project_id}`
- `PATCH /api/projects/{project_id}`
- `DELETE /api/projects/{project_id}`

## Datasets

- `GET /api/datasets`
- `POST /api/datasets/upload`
- `POST /api/datasets/samples/{sample_name}`
- `GET /api/datasets/{dataset_id}`
- `GET /api/datasets/{dataset_id}/versions`
- `GET /api/datasets/{dataset_id}/versions/{version_id}`
- `GET /api/datasets/{dataset_id}/versions/{version_id}/profile`
- `GET /api/datasets/{dataset_id}/versions/{version_id}/schema`
- `PATCH /api/datasets/{dataset_id}/versions/{version_id}/schema`
- `GET /api/datasets/{dataset_id}/versions/{version_id}/pii-scan`
- `POST /api/datasets/{dataset_id}/versions/{version_id}/pii-actions`
- `DELETE /api/datasets/{dataset_id}`

## Experiments

- `GET /api/experiments`
- `POST /api/experiments/validate`
- `POST /api/experiments`
- `GET /api/experiments/{experiment_id}`
- `PATCH /api/experiments/{experiment_id}` (only before execution, or create a new immutable revision)
- `POST /api/experiments/{experiment_id}/runs`
- `GET /api/experiments/{experiment_id}/runs`

## Runs

- `GET /api/runs/{run_id}`
- `GET /api/runs/{run_id}/status`
- `GET /api/runs/{run_id}/events` (SSE if supported; polling fallback required)
- `POST /api/runs/{run_id}/cancel`
- `POST /api/runs/{run_id}/retry-failed`
- `GET /api/runs/{run_id}/results`
- `GET /api/runs/{run_id}/recommendation`

## Results and artifacts

- `GET /api/runs/{run_id}/results/utility`
- `GET /api/runs/{run_id}/results/fidelity`
- `GET /api/runs/{run_id}/results/privacy`
- `GET /api/runs/{run_id}/results/quality`
- `GET /api/runs/{run_id}/results/explainability`
- `GET /api/runs/{run_id}/artifacts`
- `GET /api/artifacts/{artifact_id}/download`
- `GET /api/runs/{run_id}/synthetic/preview`
- `GET /api/runs/{run_id}/synthetic/distributions`

## Reports

- `POST /api/runs/{run_id}/reports`
- `GET /api/reports`
- `GET /api/reports/{report_id}`
- `GET /api/reports/{report_id}/download`

## Compatibility with current endpoints

Map or wrap current endpoints such as:

- `/api/results/summary`
- `/api/results/utility`
- `/api/results/fidelity`
- `/api/results/privacy`
- `/api/synthetic/preview`
- `/api/figures/{name}`
- `/api/studio/upload`
- `/api/studio/run`
- `/api/studio/status/{job_id}`
- `/api/studio/download/{job_id}/{generator}`
- `/api/studio/report/{job_id}`
- `/api/tests/run`

Do not remove current routes until the new frontend uses stable replacements and compatibility has been tested. Keep `/api/tests/run` developer-only or behind a development-mode guard.

All API responses should use consistent structured error objects, for example:

```json
{
  "error": {
    "code": "INVALID_DATASET_SCHEMA",
    "message": "The selected target column contains only one class.",
    "details": {}
  }
}
```

Do not expose stack traces, secrets, absolute file paths, or raw PII in user-facing API errors.

---

# 10. Suggested persistence schema

Adapt naming and fields to the repository's ORM/database approach.

## Project

- `id`
- `name`
- `description`
- `created_at`
- `updated_at`

## Dataset

- `id`
- `project_id`
- `name`
- `source_type` (`upload` / `sample`)
- `created_at`

## DatasetVersion

- `id`
- `dataset_id`
- `version_number`
- `file_artifact_id`
- `sha256`
- `row_count`
- `column_count`
- `schema_json`
- `confirmed_schema_json`
- `profile_json`
- `pii_scan_json`
- `created_at`

## Experiment

- `id`
- `project_id`
- `dataset_version_id`
- `name`
- `description`
- `target_column`
- `positive_class`
- `configuration_json`
- `configuration_hash`
- `status`
- `created_at`
- `updated_at`

## ExperimentRun

- `id`
- `experiment_id`
- `master_seed`
- `protocol_json`
- `software_versions_json`
- `status`
- `started_at`
- `completed_at`
- `error_summary`

## RunJob

- `id`
- `run_id`
- `scarcity_level`
- `repetition_index`
- `generator_name` (nullable for baseline)
- `synthetic_ratio` (nullable for baseline)
- `classifier_name`
- `status`
- `progress_stage`
- `started_at`
- `completed_at`
- `error_code`
- `error_details_safe`

## MetricResult

- `id`
- `run_job_id`
- `evaluation_split`
- `metric_name`
- `metric_value`
- `support_json`
- `created_at`

## DiagnosticResult

- `id`
- `run_job_id`
- `dimension` (`fidelity` / `quality` / `privacy` / `explainability`)
- `diagnostic_name`
- `value_json`
- `interpretation_json`

## Artifact

- `id`
- `run_id`
- `run_job_id` (nullable)
- `artifact_type`
- `storage_key`
- `filename`
- `mime_type`
- `size_bytes`
- `sha256`
- `metadata_json`
- `created_at`

## RunEvent

- `id`
- `run_id`
- `run_job_id` (nullable)
- `timestamp`
- `level`
- `stage`
- `message_safe`
- `details_json`

---

# 11. Security, privacy, and reliability requirements

## Upload security

- Validate file extension and content type; do not trust either alone.
- Enforce upload size, row, and column limits.
- Generate server-side filenames.
- Store uploaded files outside the public web directory.
- Prevent path traversal and arbitrary file reads.
- Use safe CSV parsing and explicit error handling.
- Do not execute formulas, scripts, or code from CSV cells.

## PII handling

- Do not print raw values from flagged columns to logs.
- Require review of PII actions.
- Make clear what is excluded, dropped, or pseudonymised.
- Do not treat high-cardinality detection as proof of personal information.
- Do not call pseudonymised records anonymous.

## Data retention

- Clearly state where uploaded data and generated artifacts are stored.
- Provide delete actions.
- Delete associated artifacts when a dataset/project is deleted, subject to a clear confirmation.
- Do not silently retain uploaded data indefinitely without telling the user.

## Operational reliability

- Handle partial failures at job level.
- A failed generator must not erase successful results from other jobs.
- Retry only failed, retryable jobs.
- Persist status/logs across refreshes and backend restarts.
- Avoid duplicate job execution.
- Record package versions and seeds.

---

# 12. Demo mode and mentor presentation

A mentor must be able to understand the product without waiting for a long CTGAN or TVAE training process.

Implement a clearly labelled **Explore sample experiment** experience using the credit_g benchmark.

Requirements:

- Ship an actual precomputed result fixture generated by the current pipeline, not hand-written arbitrary chart values.
- Include provenance: dataset, run configuration, seeds, package versions, creation date, and methodology.
- Mark all demo results visibly as `Sample experiment` or `Precomputed benchmark`.
- Let the user explore the same Results Lab components as a real run.
- Allow a user to start a new live experiment from the sample configuration.
- If no verified fixture exists, generate it from the pipeline before shipping. Do not fabricate one to fill the screen.

Mentor demo narrative:

1. Start with a dataset containing limited labelled observations.
2. Show how ScarcityLab profiles the dataset.
3. Configure scarcity levels and synthetic generation strategies.
4. Show real-only versus augmented model performance.
5. Highlight that the most statistically faithful generator is not necessarily the one with the best downstream utility.
6. Show that augmentation may help under severe scarcity but hurt when more real data is available.
7. Inspect privacy-risk diagnostics with appropriate limitations.
8. Export the reproducible report.

Use only results that are actually supported by the experiment record. Existing reported credit_g findings may be included after verifying them against stored run results and test code.

---

# 13. Testing and acceptance criteria

Keep all existing passing tests. The current project reports 29 passing pytest tests; verify the actual baseline before changing code and do not reduce coverage of existing behaviour.

## 13.1 Backend tests

### Dataset tests

- valid CSV upload;
- malformed CSV rejection;
- empty file rejection;
- file-size/row/column limits;
- schema inference;
- user-confirmed schema persistence;
- PII scanner signals and false-positive handling;
- safe filename/path behaviour;
- dataset version immutability.

### Experiment tests

- valid config accepted;
- missing target rejected;
- single-class target rejected;
- unsupported type combination rejected with explanation;
- execution matrix count correct;
- scarcity samples stratified;
- synthetic ratio count correct;
- SMOTE neighbour constraints handled;
- duplicate launch prevented;
- cancellation and failure states persisted.

### Leakage tests

Use spies or controlled fixtures to prove:

- final test rows never reach generator `.fit()`;
- final test rows never reach preprocessing `.fit()`;
- validation data is not used to fit encoders/scalers/generators;
- the same validation fold is used for baseline and augmented comparison;
- final test is used only after selection is locked.

### Metrics tests

- positive class handled correctly;
- undefined ROC-AUC/PR-AUC handled clearly;
- F1 delta computed correctly;
- repeated-run mean/std/interval calculations tested;
- fidelity metric direction and reference set documented;
- DCR formula and denominator tested;
- recommendation rules deterministic and tested.

### Artifact/report tests

- downloads return correct files;
- exports carry correct metadata;
- report includes configuration, split protocol, run seeds, results, and limitations;
- deletion cleans associated artifacts safely.

## 13.2 Frontend tests

- route navigation and deep-link refresh;
- upload validation and progress;
- schema/target selection;
- experiment wizard validation;
- launch and cancel flow;
- status refresh after browser reload;
- results filters and charts;
- empty, loading, error, and completed states;
- synthetic/real provenance labels;
- download action;
- light/dark theme;
- keyboard navigation for core workflows.

## 13.3 End-to-end acceptance journey

A release is not complete until the following can be done from the UI:

1. Create a project.
2. Add the `credit_g` sample dataset.
3. Inspect its schema and profile.
4. Select the target and positive class.
5. Create an experiment with at least one scarcity level, generator, ratio, and classifier.
6. Validate the experiment configuration.
7. Launch a real run.
8. Refresh the browser while it is running and see the same persisted job.
9. Observe real progress and logs.
10. View completed results.
11. Compare against the matched real-only baseline.
12. Inspect fidelity, quality, and privacy diagnostics.
13. See a recommendation with evidence links and caveats.
14. Preview and download generated synthetic data with provenance metadata.
15. Download a report.
16. Run the automated test suite successfully.

A release that only shows static charts or precomputed screens does not pass this acceptance test. Precomputed demo mode is an additional experience, not a substitute for live runs.

---

# 14. Performance and usability requirements

- Do not load entire large CSVs into the browser just to show a preview.
- Use paginated APIs and bounded previews.
- Use chart aggregation/downsampling for large datasets.
- Avoid rerendering the entire results page when a filter changes.
- Show actual run counts and expected workload before launching.
- Handle a run with hundreds of combinations without rendering hundreds of giant cards.
- Keep long logs virtualised or paginated.
- Provide clear explanations for long-running generator training.
- Do not promise an execution-time estimate unless it is based on measured history or a transparent heuristic.

---

# 15. Build order and definition of done

Implement in this order. Each phase must be runnable and tested before moving on.

## Phase 0 — Repository audit

Deliver:

- current architecture map;
- list of working endpoints and frontend pages;
- current test baseline;
- known technical debt;
- plan mapping existing components to the new product.

Done when the agent understands the repository and has not broken it.

## Phase 1 — Product shell and persistence

Build:

- navigation and page shell;
- light/dark theme tokens;
- project list and creation;
- dataset/experiment domain entities;
- persistent storage and migrations;
- stable route handling.

Done when a user can create a project and see it after refresh.

## Phase 2 — Dataset Explorer

Build:

- CSV upload;
- built-in sample dataset registration;
- dataset versioning;
- profiling and schema explorer;
- distributions;
- data quality;
- PII review/actions.

Done when a user can upload or select a dataset, inspect it, adjust schema roles, and persist the confirmed version.

## Phase 3 — Experiment Designer

Build:

- guided wizard;
- target and positive class selection;
- scarcity level configuration;
- generator, ratio, balancing, classifier, and repetition settings;
- evaluation protocol disclosure;
- execution matrix calculation;
- configuration validation and persistence.

Done when the user can create and validate a complete experiment without launching it.

## Phase 4 — Execution Center

Build:

- persisted worker/job system;
- real progress and structured logs;
- cancellation;
- failure isolation and retry;
- browser-refresh resilience.

Done when a real experiment can run and recover its state after browser refresh.

## Phase 5 — Results Lab and recommendations

Build:

- Data Scarcity Curve;
- baseline/augmented comparisons;
- repeated-run aggregation and uncertainty;
- fidelity and quality analysis;
- privacy-risk diagnostics with caveats;
- SHAP comparisons;
- deterministic recommendation engine;
- trade-off explorer.

Done when results are entirely pipeline-backed and traceable to run IDs/configuration.

## Phase 6 — Synthetic Explorer and reports

Build:

- real/synthetic/combined table previews;
- distribution comparison;
- safe exports with provenance;
- reproducible HTML report and optional PDF.

Done when a user can inspect, export, and explain generated data.

## Phase 7 — Final product hardening

Build:

- demo/sample experiment mode;
- accessibility and responsive polish;
- errors and empty states;
- security and retention controls;
- full backend/frontend/end-to-end tests;
- user-facing setup and methodology documentation.

Done when the full acceptance journey works from the browser and all required tests pass.

---

# 16. Final deliverables expected from the implementation agent

At the end, provide:

1. A working ScarcityLab application, not a mockup.
2. A clean, navigable landing page and application workspace.
3. Complete Dataset Explorer, Experiment Designer, Execution Center, Results Lab, Synthetic Explorer, and Reports workflows.
4. Persistent projects, dataset versions, experiments, runs, events, and artifacts.
5. Correctly isolated train/validation/final-test methodology.
6. Repeated experiments and uncertainty reporting.
7. Evidence-linked, deterministic recommendations.
8. Privacy-risk language that does not overclaim.
9. Clearly labelled precomputed mentor-demo experiment.
10. Backend and frontend tests, including leakage-focused tests.
11. `.env.example` or equivalent configuration template with no secrets.
12. Updated `README` with installation, development, testing, sample workflow, architecture, data storage, and limitations.
13. A brief implementation report stating what was completed, what remains, test results, and known limitations.

## Final product quality bar

A mentor should be able to open ScarcityLab, understand the problem in under a minute, run or inspect a controlled experiment, see exactly where synthetic augmentation helps or hurts, inspect its fidelity and privacy-risk diagnostics, and export the evidence.

**The product succeeds when it helps a user make a better decision about synthetic data — including the decision not to use it.**
