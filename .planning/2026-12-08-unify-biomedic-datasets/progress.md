# Progress Log

Use this file as a chronological record of work completed, files changed, tests run, and errors encountered.

## Session: [DATE]

Record the date of this work session.

### Phase 1: [Title]

Record actions and files for this phase. Use only `pending`, `in_progress`, or `complete` for status, and include the start timestamp.

- **Status:** in_progress
- **Started:** [timestamp]
- Actions taken:
  -
- Files created/modified:
  -

### Phase 2: [Title]

Use the same structure for each additional phase.

- **Status:** pending
- Actions taken:
  -
- Files created/modified:
  -

## Follow-up: December 8, 2026 — Fix_Cystic

- Checked `E:/Kuliah/Dataset/Fix_Data_FP_Biomedic/Fix_Cystic`: the path does not exist. A search under `E:/Kuliah/Dataset` found only the original Cystic Duct source directory and archive under `_FP_source_20261208/Fix_Cystic`.
- Matched all 374 source Endoscapes JPGs against the active manifest and SHA-256 of the installed files; zero missing and zero extra. All 374 are class 8 positives: 256 train, 65 val, 53 test.
- No dataset files, split assignments, or class counts changed. Do not reimport the original batch; a distinct batch requires an accessible source path.

## Follow-up: Kaggle baseline handoff

- Built `E:/Kuliah/Dataset/Fix_Data_FP_Biomedic_Kaggle_Baseline.zip` and `E:/Kuliah/Dataset/Fix_Data_FP_Biomedic/Kaggle_Baseline.ipynb`. The archive includes only 8,080 approved image-label pairs and supporting metadata; the canonical dataset and splits remain unchanged.
- Verified image SHA-256, 91,996 polygon rows (class ID, coordinate count/range and manifest class presence), ZIP extraction, and notebook preflight against the original allowlists: 4,480 train, 1,360 val, 2,240 test. All 640 video12 frames stay in test.
- Not uploaded or run on Kaggle. Phase 7 covers the portable baseline only. Full 13-class coverage remains incomplete, and the new Fix_Cystic batch is not present at the intake path.
- Rechecked the two baseline artifacts, `audit.json`, `class_split_summary.csv`, and the intake path. Both artifacts remain available; `Fix_Cystic` is still absent. Combined validation is still missing Connective Tissue and Hepatic Vein. The main YOLO training list still has no Hepatic Vein or Liver Ligament positives. No changes to dataset assets, splits, or phase status.

## Follow-up: Final Project FIX notebook compatibility

- Audited the five notebooks in `Final Project FIX`. Code cells compile after excluding the shell-install magic; none have saved executions. Ran only the read-only first input check from each notebook against the unified dataset root: all five stopped at the CholecSeg8k watershed-mask lookup.
- Notebook 01 expects raw CholecSeg8k masks and CholecInstanceSeg JSON and keeps the legacy split, in which `video12` is train. The four 02 variants expect the legacy prep schema (`name`, `img`, `mask`, `clip`, `frame_idx`, `classes`), flat labels/masks, `split.json`, and `gestur_grasper_hook.csv`. The unified dataset has a different schema and nested paths; the Kaggle baseline ZIP also has no semantic masks.
- Verified that all 2,240 main test semantic masks exist in the unified root and that all 640 `video12` frames are test only. For the new split, adapt the four shared loaders/evaluators to the approved manifest and resolve semantic-mask paths from it; regenerate gesture split assignments if retaining that evaluation. Use fresh checkpoints and a separate working/output directory (current notebooks delete their model run folder and temporary data folder).
- Compatibility audit complete; notebook and dataset files unchanged. No full notebook run, package installation, upload, or GPU training performed. Phase 7 remains complete only for the separate Kaggle baseline handoff.

## Follow-up: Final Project FIX notebook adaptation

- Updated all five notebooks in place. Notebook 01 audits the unified dataset without rebuilding it; the four 02 variants read the same `multiclass_yolo` selection, generate runtime paths, read exact semantic masks from the manifest, and write to isolated run directories. Training and test scoring default to off.
- Created `protocols/gesture_grasper_hook.csv` with 1,902 rows verified against matching frame keys and original image paths. No legacy split is encoded in the sidecar; gesture evaluation joins against the current manifest. Dataset images, masks, labels, and split membership were not changed.
- All five notebook preflights passed with the installed Ultralytics 8.4.215 reader and exact list/label comparisons: 4,480 train, 1,360 val, 2,240 test, all 640 video12 frames in test. All four models trained for one real CPU epoch on 8 train and 8 val frames, saved a temporary checkpoint, and ran instance/raster, tracker, robustness, latency, and gesture checks on a validation sample only. No final test metrics, Kaggle upload, GPU test, or full training run.
- Kaggle use requires attaching the extracted unified dataset with the manifest and semantic masks, not the earlier image/label-only baseline ZIP. Dataset coverage limits and Blood-only evaluation remain unchanged.
- Verified the user's local notebook 02 run `20261209_022707_546944`: generated YAML and lists match all approved paths exactly (4,480 train, 1,360 val, 2,240 test, all 640 video12 frames in test); the coverage CSV exists. This run is preflight only, with no checkpoint. No dataset or notebook changes; Phase 8 remains complete for compatibility, not full training or 13-class coverage.

- Rechecked `class_split_summary.csv` and `class_frame_counts.csv` to explain zero-positive preflight rows: they count YOLO polygons in the selected split, not whether the combined root has masks for that class. No dataset, notebook, or phase changes.
- Clarified the evaluation implication: report positive-class detection as N/A for a split with no relevant ground-truth positives; other classes can still be scored, and separately scoped masks (e.g. LC-HemSeg Blood) support a separate evaluation. No new run or phase change.

## Follow-up: Score the user's model on all 13 classes

- Checked local project and run outputs, model locations, and dataset ZIP indexes for a Biomedic checkpoint. The new unified notebook run contains preflight only. The unrelated `Downloads/best.pt` records `road.yaml`; no compatible trained checkpoint was located. No user-model scores calculated.
- Added `tools/eval_unified_classes.py` and its regression tests. Reports class-wise pixel IoU/Dice with the test source named: 11 classes on Cholec (2,240 frames), Blood on unflagged LC-HemSeg (1,356 frames, 1,152 positives), Cystic Duct on positive-only Endoscapes (53 frames). These are separate protocols, not a single pooled 13-class mAP.
- All 3 regression tests passed; all selected test ground-truth records were decoded or verified empty, and inference/report generation passed on one validation sample per source with an untrained model, not on the test set. Phase 9 remains in progress until the user-model checkpoint and held-out provenance are available. No split or notebook edited.

## Follow-up: User correction — prioritize balanced splits

- The user reaffirmed that positive-frame distribution per class across train, val, and test is the deliverable. A separate evaluator does not satisfy it. Paused the evaluation work and checked the live manifest without changing labels or split assignments.
- Current YOLO inputs still lack Hepatic Vein and Liver Ligament in train; Connective Tissue, Blood, Hepatic Vein, and Liver Ligament in val; and Blood and Cystic Duct in test. Connective Tissue and Hepatic Vein have only two positive operations each across the combined inventory; the Hepatic Vein train source is partial. All 640 Cholec `video12` frames are in test. The additional `Fix_Cystic` intake path is still absent.
- Confirm balance target and acceptable source/annotation scope before any redistribution; preserve whole-operation isolation and do not count partial labels as complete multiclass labels.
- The clarification form timed out without either decision. No redistribution, sourcing, or evaluator work was performed; Phase 10 remains in progress pending the user's reply.

- The user replied: every class should have a positive in each split; no public dataset search. Rechecked the live manifest, YOLO image lists, available local source/ZIP indexes and the `Fix_Cystic` intake path. The existing multiclass YOLO inputs fill 31/39 class-split cells, equal to the sum of `min(3, number of positive operations)` over the 13 classes. The combined mask inventory still has only two positive operation IDs each for Connective Tissue and Hepatic Vein, so even counting partial sources cannot meet coverage without further verified labels. No split, label, or notebook changes; Phase 10 remains open on this blocker.

## Follow-up: review of the alternative split strategy

- Compared the screenshot with the original Cholec split and active manifest. Blood `video01` remains train, Hepatic Vein `video12` moved from original train to test (all 640 frames), and Liver Ligament `video09` was already test in the original split. Current YOLO test has 316 Hepatic Vein and 240 Liver Ligament positive frames, but no Blood or Cystic Duct positives.
- Recounted coverage: main YOLO 31/39; combined mask inventory 37/39 before excluding provisional/scoped annotations. Holding out existing supplementary sources is appropriate for secondary evaluation, but does not solve missing validation operations or make partial labels multiclass-ready. Consider expert-verified annotations on independent existing local footage if the 39/39 requirement remains mandatory.
- No dataset files, splits, annotations, notebooks, or phase statuses changed. No new dataset sourcing or training was performed.

## Follow-up: unified corpus and external operations per split

- User wants one dataset and protocol across all sources, with at least one external operation in each split. The live manifest already contains 33 external operation IDs in train, 14 in val, and 15 in test. Source metadata remains useful for provenance, not as a requirement to train separate models.
- Verified zero cross-split operation IDs or identical pixel hashes in the manifest. The existing audit also records no known CAMMA overlaps or perceptual candidates; unpublished operation/patient identities cannot be independently ruled out. All 640 frames of `video12` remain test-only.
- Source representation does not imply class coverage: the combined masks still fill 37/39 class-split cells, missing Connective Tissue and Hepatic Vein in val. Current YOLO lists still match the 31/39 fully scoped selection; partial annotations must be completed or handled explicitly before they can supply unified multiclass supervision. No data, split, notebook, or phase status changed.

## Test Results

Record each test, its input, expected result, actual result, and status.

| Test | Input | Expected | Actual | Status |
|------|-------|----------|--------|--------|
|      |       |          |        |        |

## Error Log

Record distinct errors with timestamps, attempt numbers, and resolutions so failed approaches are not repeated.

| Timestamp | Error | Attempt | Resolution |
|-----------|-------|---------|------------|
|           |       | 1       |            |

## 5-Question Reboot Check

Complete this table when resuming work to confirm the current phase, destination, goal, findings, and completed actions.

| Question | Answer |
|----------|--------|
| Where am I? | Phase X |
| Where am I going? | Remaining phases |
| What's the goal? | [goal statement] |
| What have I learned? | See findings.md |
| What have I done? | See above |

---

*Update this log after completing a phase or encountering an error.*
