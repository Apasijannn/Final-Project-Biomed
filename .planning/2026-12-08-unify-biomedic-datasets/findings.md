# Findings & Decisions

Use this file to record requirements, discoveries, decisions, issues, resources, and observations that should survive context changes.

## Requirements

List the specific requirements captured from the user request.

-

## Research Findings

- Four sources already in target root. Baseline images are in sibling archive; 17 videos, 8,080 tracked frames.
- Baseline Hepatic Vein only in video12; move the whole video to test. Invalidate checkpoint trained using legacy video12 for this new test.
- Roboflow train and valid filenames identify the same operation pKuJ4uH9odI. Hold them together in project train, partial only.
- LC-HemSeg official hospital val/test unchanged. Keep review flags and exclusions; do not treat as 13-class labels.
- Published ATLAS palette explicitly distinguishes cystic duct (13), hepatic vein (15), ligament (16). Use exact verified color/index IDs for accepted direct mappings; ligament remains provisional.
- Combined validation still has no mask positives for Connective Tissue or Hepatic Vein. Only two source operations have positives for each class, so regrouping cannot supply three independent splits.
- External lead for Hepatic Vein: the laparoscopic liver resection study under DOI 10.1038/s41746-026-02989-5 reports pixel masks but states the dataset is not public, available from the corresponding author on reasonable request. It is also a different procedure. Not included.
- SASVi (DOI 10.1007/s11548-025-03408-y) produces model-derived dense masks; do not count them as independent expert validation labels. CholecT50's local JSON exports likewise do not supply the required segmentation masks.
- Final handoff: class_split_summary.csv compares combined masks against the main YOLO labels; protocols/blood_eval.csv is the Blood-only evaluation manifest, with source-empty rows and conflicts explicitly distinguished.

## Technical Decisions

Record significant architecture and implementation choices with their rationale.

| Decision | Rationale |
|----------|-----------|
|          |           |

## Issues Encountered

Record blockers or unexpected problems and how they were resolved.

| Issue | Resolution |
|-------|------------|
|       |            |

## Resources

List useful URLs, file paths, API references, and documentation links.

-

## Visual/Browser Findings

Capture relevant facts from images, PDFs, dashboards, and browser results as text while the evidence is available.

-

---

*Update this file after significant discoveries so important evidence remains available.*
