# Task Plan: Konsolidasi dataset FP Biomedic

Use this file as the durable roadmap for the task. Create it before complex work and keep it current as phases change.

## Goal

State the intended end result in one clear sentence.

Use the existing local dataset to provide at least one verified positive YOLO frame for each of the 13 classes in every split (39/39 class-split cells). No fixed ratio or new public dataset. Keep each operation in one split and all `video12` frames in test; do not invent annotations.

## Next Step

Wait for the location of any existing local compatible annotations not yet in the manifest. Without additional usable labels, keep the original split: moving whole operations cannot increase the 31/39 baseline YOLO coverage. Separate evaluation is not a substitute.

## Current Phase

The user confirmed that presence in all three splits is enough and no public dataset search is wanted. The current fully scoped YOLO inputs reach 31/39 cells, which matches the upper bound from available positive operations. Even the combined mask inventory has only two positive operations each for Connective Tissue and Hepatic Vein. The 39/39 requirement is blocked on local annotations; no split changes have been made.

## Phases

Break the task into three to seven verifiable phases. Use only `pending`, `in_progress`, or `complete` for each status and update the value when work advances.

### Phase 1: Requirements & Discovery

- [ ] Understand user intent
- [ ] Identify constraints and requirements
- [x] Confirmed sources, project taxonomy, original splits and constraints.
- **Status:** complete

### Phase 2: Planning & Structure

- [ ] Define technical approach
- [ ] Create project structure if needed
- [x] Whole-operation holdout and separate partial annotation protocol documented.
- **Status:** complete

### Phase 3: Implementation

- [ ] Execute the plan step by step
- [ ] Write code to files before executing
- [x] Staged all sources and installed the verified root with a reversible backup.
- **Status:** complete

### Phase 4: Testing & Verification

- [ ] Verify all requirements met
- [ ] Document test results in progress.md
- [x] Verified image hashes, paths, counts, and operation isolation; recorded unresolved clinical provenance and dataset coverage limits.
- **Status:** complete

### Phase 5: Delivery

- [ ] Review all output files
- [ ] Ensure deliverables are complete
- [x] Prepared STATUS_SPLIT.txt, audit.json, and class_frame_counts.csv. All-class split coverage is blocked by missing independent validation masks, not a file transfer.
- **Status:** complete

### Phase 6: Additional Cystic Duct batch

- [x] Checked the requested intake path and located the original Endoscapes backup.
- [x] Matched all 374 original Endoscapes JPGs and hashes to the active dataset; no reimport needed.
- [ ] If a distinct batch is supplied, verify its frame/annotation pairing, label scope, and operation overlap before adding it and regenerating the reports.
- **Status:** pending

### Phase 7: Kaggle baseline handoff

- [x] Exported the current approved YOLO subset and notebook that generates portable Kaggle paths. Operation splits and partial-label handling were unchanged.
- [x] Verified the archive and local notebook preflight against the approved image lists. Kaggle GPU training was not run; this is a baseline, not complete 13-class coverage.
- **Status:** complete

### Phase 8: Unified dataset notebook compatibility

- [x] Switched notebook 01 to a read-only unified-dataset preflight and all four 02 variants to the same manifest-backed loader and semantic evaluator.
- [x] Preserved operation holdouts and partial-label separation, isolated working directories, and verified real Ultralytics list/label reads and CPU training/evaluation smoke tests for all four model variants.
- **Status:** complete

### Phase 9: Per-class model evaluation across test sources

- [x] Identified a test mask source for every class. No compatible trained Biomedic checkpoint found locally; Downloads/best.pt targets road segmentation.
- [x] Implemented and verified the separate-protocol evaluator with Cholec main test, unflagged Blood test, and positive-only Cystic Duct test. Decoded the full test ground truth and exercised inference on validation samples only.
- [ ] Score a compatible holdout checkpoint only if requested after the split work.
- **Status:** pending

### Phase 10: Per-class coverage and split balance

- [x] Checked the live training manifest and verified the existing coverage gaps and fixed `video12` test holdout.
- [x] Confirmed that every class needs a positive in every split; no fixed ratio and no new public-source search.
- [x] Verified the actual YOLO lists and the operation-based upper bound: 31/39 cells are filled now, and redistributing the same whole operations cannot increase that number.
- [ ] Incorporate compatible local annotations if supplied, then verify all 39 cells and operation exclusivity before replacing the baseline. Blocked with the current verified labels.
- **Status:** in_progress

## Key Questions

Record important questions and replace them with answers as they are resolved.

1. [Question to answer]
2. [Question to answer]

## Decisions Made

Record significant choices and the reason for each one.

| Decision | Rationale |
|----------|-----------|
|          |           |

## Errors Encountered

Record each distinct error, the attempt number, and the resolution. Change the approach before retrying a failed action.

| Error | Attempt | Resolution |
|-------|---------|------------|
| Foreground build timed out | 1 | Continued in a tracked background job and reused verifiable staging files. |
| Two source polygons rasterized to zero | 2 | Retained image, omitted subpixel annotation, and recorded its source ID. |
| Roboflow paths exceeded Windows path length in backup | 1 | Shortened backup root and verified remapped source paths and image SHA-256. |

## Notes

- Update phase status as work progresses: `pending` to `in_progress` to `complete`.
- Re-read the goal and next step before major decisions.
- Log errors promptly so failed approaches are not repeated.
