#!/usr/bin/env python
"""
CEBRATraining/run_inductive_cv.py
=================================
CLI runner for strictly inductive (leakage-free) grouped cross-validation on
NeuroDyads EEG datasets.

Addresses the limitations documented in ``RESULTS_STATUS.md``:
  - Replaces transductive encoder fitting with fold-local channel z-scoring and
    fold-local encoder training on training groups only, followed by strictly
    out-of-sample projection of held-out dyads/participants.
  - Supports multi-seed stability runs (``--seeds 0 1 2``) with out-of-sample
    embedding consistency (linear-alignment R^2).
  - Records balanced accuracy, macro-F1, per-class recall, confusion matrices,
    recording/group majority-vote accuracy, pairwise binary decoding, and
    resolved compute-device + package-version provenance.
  - Supports alphanumeric participant IDs (e.g. Dyad 18's ``59a``, ``59b``).
  - Supports fold-level checkpointing and idempotent resume.

Examples
--------
1) Speaker-first dyad AQ-magnitude (inductive 5-fold stratified group CV):

    python CEBRATraining/run_inductive_cv.py \\
        --mode dyad-manifest \\
        --data-dir "/path/to/Filtered CEBRA Inputs/fullband250" \\
        --manifest "/path/to/Filtered CEBRA Inputs/fullband250/fullband250_manifest.csv" \\
        --target aq_magnitude \\
        --cv-strategy stratified_group_kfold --n-splits 5 \\
        --seeds 0 1 2 \\
        --out-dir results/inductive_cv/dyad_aq_magnitude

2) Participant conversational states (inductive Leave-One-Dyad-Out):

    python CEBRATraining/run_inductive_cv.py \\
        --mode state-edfs \\
        --input-dir "/path/to/Resampled250" \\
        --gender-json results/gender_analysis/gender_metadata_audit.json \\
        --group-by dyad \\
        --cv-strategy logo \\
        --out-dir results/inductive_cv/participant_states_lodo

3) Fast linear spherical-PCA baseline + transductive leakage comparison:

    python CEBRATraining/run_inductive_cv.py \\
        --mode dyad-manifest \\
        --data-dir "/path/to/fullband250" \\
        --manifest "/path/to/fullband250_manifest.csv" \\
        --encoder pca \\
        --compare-transductive \\
        --out-dir results/inductive_cv/pca_baseline
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import inductive_cv as icv  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "Strictly inductive (leakage-free) grouped cross-validation for "
            "NeuroDyads CEBRA (or linear spherical-PCA baseline) embeddings."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Dataset mode & paths
    ap.add_argument(
        "--mode",
        required=True,
        choices=["dyad-manifest", "state-edfs"],
        help="Input dataset format.",
    )
    ap.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="[dyad-manifest] Folder containing stacked speaker-first .npy files.",
    )
    ap.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="[dyad-manifest] Path to manifest CSV (e.g. fullband250_manifest.csv).",
    )
    ap.add_argument(
        "--target",
        default="aq_magnitude",
        choices=["aq_magnitude", "aq_delta6"],
        help="[dyad-manifest] Target label scheme.",
    )
    ap.add_argument(
        "--drop-daq",
        type=int,
        nargs="*",
        default=[7],
        help="[dyad-manifest, target=aq_delta6] |dAQ| values to drop.",
    )
    ap.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="[state-edfs] Folder of uniform-rate speak/listen/rest EDF files.",
    )
    ap.add_argument(
        "--states",
        nargs="+",
        default=["speak", "listen", "rest"],
        help="[state-edfs] State labels to include (participants must have all).",
    )
    ap.add_argument(
        "--group-by",
        default="dyad",
        choices=["dyad", "participant"],
        help="[state-edfs] Grouping unit for outer CV holdout ('dyad' removes session leakage).",
    )
    ap.add_argument(
        "--gender-json",
        type=Path,
        default=None,
        help="[state-edfs] Optional gender_metadata_audit.json for cohort matching / sex filtering.",
    )
    ap.add_argument(
        "--sex",
        default="all",
        choices=["all", "M", "F"],
        help="[state-edfs] Optional sex subset (requires --gender-json for M/F).",
    )
    ap.add_argument(
        "--include-flagged",
        action="store_true",
        help="Include artifact-flagged dyads/participants (excluded by default).",
    )
    ap.add_argument(
        "--max-samples-per-file",
        type=int,
        default=None,
        help="Optional per-recording sample cap (useful for quick smoke tests).",
    )

    # CV & evaluation options
    ap.add_argument(
        "--out-dir",
        required=True,
        type=Path,
        help="Output directory for checkpoints, predictions, CSV/JSON/MD reports, and figures.",
    )
    ap.add_argument(
        "--cv-strategy",
        default="logo",
        choices=["logo", "group_kfold", "stratified_group_kfold"],
        help="Outer grouped cross-validation splitting scheme.",
    )
    ap.add_argument(
        "--n-splits",
        type=int,
        default=5,
        help="Number of outer folds for group_kfold / stratified_group_kfold.",
    )
    ap.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[0],
        help="One or more random initialization seeds (multi-seed reports mean ± SD & consistency).",
    )
    ap.add_argument(
        "--split-seed",
        type=int,
        default=0,
        help="Random seed for stratified_group_kfold splitting (kept fixed across --seeds).",
    )
    ap.add_argument(
        "--decoders",
        nargs="+",
        default=["knn5", "logreg", "svm_linear"],
        choices=list(icv.SUPPORTED_DECODERS),
        help="Fold-local downstream decoders evaluated on out-of-sample embeddings.",
    )
    ap.add_argument(
        "--max-train-eval-samples",
        type=int,
        default=24000,
        help="Segment-balanced cap on training-fold samples used to fit decoders (0 = unlimited).",
    )
    ap.add_argument(
        "--max-test-eval-samples",
        type=int,
        default=10000,
        help="Segment-balanced cap on test-fold samples evaluated per fold (0 = unlimited).",
    )
    ap.add_argument(
        "--pairwise",
        action="store_true",
        default=None,
        help="Force pairwise binary 5-NN OOF evaluation (auto-enabled when 3..6 classes).",
    )
    ap.add_argument(
        "--no-pairwise",
        action="store_true",
        help="Disable pairwise binary OOF evaluation.",
    )
    ap.add_argument(
        "--compare-transductive",
        action="store_true",
        help="Also run the legacy transductive baseline on identical folds to quantify leakage.",
    )

    # Encoder options
    ap.add_argument(
        "--encoder",
        default="cebra",
        choices=["cebra", "pca"],
        help="Embedding encoder: 'cebra' (default) or 'pca' (fast linear spherical-PCA baseline).",
    )
    ap.add_argument(
        "--conditional",
        default="time_delta",
        choices=["time_delta", "time"],
        help="[cebra] 'time_delta' (supervised) or 'time' (unsupervised CEBRA-Time).",
    )
    ap.add_argument(
        "--output-dimension",
        type=int,
        default=3,
        help="Latent embedding dimensionality.",
    )
    ap.add_argument(
        "--max-iterations",
        type=int,
        default=5000,
        help="[cebra] Training iterations per fold.",
    )
    ap.add_argument(
        "--batch-size",
        type=int,
        default=512,
        help="[cebra] Contrastive mini-batch size.",
    )
    ap.add_argument(
        "--learning-rate",
        type=float,
        default=3e-4,
        help="[cebra] Optimizer learning rate.",
    )
    ap.add_argument(
        "--temperature",
        type=float,
        default=1.12,
        help="[cebra] InfoNCE temperature.",
    )
    ap.add_argument(
        "--time-offsets",
        type=int,
        default=10,
        help="[cebra] Positive-pair temporal offset in samples.",
    )
    ap.add_argument(
        "--device",
        default="cuda_if_available",
        help="[cebra] Compute device passed to CEBRA (e.g. 'cuda_if_available', 'cuda', 'cpu').",
    )

    # Persistence & control
    ap.add_argument(
        "--save-models",
        action="store_true",
        help="Save per-fold trained model checkpoints (can use significant disk space).",
    )
    ap.add_argument(
        "--save-embeddings",
        action="store_true",
        help="Save full per-fold out-of-sample test embeddings (.npy).",
    )
    ap.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip saving PNG summary figures.",
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="Re-run all folds even if checkpoints already exist.",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Load dataset metadata and print fold plan without training any models.",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    exclude_flagged = not args.include_flagged

    if args.mode == "dyad-manifest":
        if args.data_dir is None or args.manifest is None:
            ap.error("--mode dyad-manifest requires --data-dir and --manifest")
        dataset = icv.load_dyad_manifest_dataset(
            data_dir=args.data_dir,
            manifest_path=args.manifest,
            target=args.target,
            exclude_flagged=exclude_flagged,
            drop_daq=args.drop_daq,
            max_samples_per_file=args.max_samples_per_file,
            preload=not args.dry_run,
        )
    else:
        if args.input_dir is None:
            ap.error("--mode state-edfs requires --input-dir")
        dataset = icv.load_state_edf_dataset(
            input_dir=args.input_dir,
            states=args.states,
            group_by=args.group_by,
            gender_json=args.gender_json,
            sex=args.sex,
            exclude_flagged=exclude_flagged,
            max_samples_per_file=args.max_samples_per_file,
        )

    splits = icv.build_cv_splits(
        dataset.segments,
        strategy=args.cv_strategy,
        n_splits=args.n_splits,
        seed=args.split_seed,
    )

    if args.dry_run:
        print(f"DRY RUN — task={dataset.task_name} group_by={dataset.group_name}")
        print(
            f"  segments={len(dataset.segments)} groups={len({s.group_id for s in dataset.segments})} "
            f"classes={dataset.class_names}"
        )
        print(f"  strategy={args.cv_strategy} folds={len(splits)} seeds={args.seeds}")
        print(f"  encoder={args.encoder} decoders={args.decoders}")
        for idx, (tr, te) in enumerate(splits[:10]):
            te_grps = sorted({dataset.segments[i].group_id for i in te}, key=icv.natural_sort_key)
            print(f"    fold {idx:02d}: train_segs={len(tr)} test_segs={len(te)} test_groups={te_grps}")
        if len(splits) > 10:
            print(f"    ... ({len(splits) - 10} more folds)")
        return 0

    cebra_kwargs = {
        "conditional": args.conditional,
        "output_dimension": args.output_dimension,
        "max_iterations": args.max_iterations,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "temperature": args.temperature,
        "time_offsets": args.time_offsets,
        "device": args.device,
    }
    encoder_factory = icv.make_encoder_factory(
        encoder_name=args.encoder,
        cebra_kwargs=cebra_kwargs,
        output_dimension=args.output_dimension,
    )

    compute_pairwise: bool | None
    if args.no_pairwise:
        compute_pairwise = False
    elif args.pairwise:
        compute_pairwise = True
    else:
        compute_pairwise = None

    max_tr = None if args.max_train_eval_samples <= 0 else args.max_train_eval_samples
    max_te = None if args.max_test_eval_samples <= 0 else args.max_test_eval_samples

    summary = icv.run_inductive_cv(
        dataset=dataset,
        encoder_factory=encoder_factory,
        out_dir=args.out_dir,
        cv_strategy=args.cv_strategy,
        n_splits=args.n_splits,
        seeds=args.seeds,
        split_seed=args.split_seed,
        decoders=args.decoders,
        max_train_eval_samples=max_tr,
        max_test_eval_samples=max_te,
        compute_pairwise=compute_pairwise,
        save_models=args.save_models,
        save_embeddings=args.save_embeddings,
        compare_transductive=args.compare_transductive,
        force=args.force,
        verbose=True,
    )

    if not args.no_plots:
        icv.save_summary_figures(summary, args.out_dir)

    print("\n=== INDUCTIVE CV SUMMARY ===")
    for dec, m in summary["aggregate_across_seeds"].items():
        bal = (
            f"{m['balanced_accuracy_mean']:.4f} ± {m['balanced_accuracy_std']:.4f}"
            if m["balanced_accuracy_mean"] is not None
            else "n/a"
        )
        print(
            f"  {dec:12s}  acc={m['accuracy_mean']:.4f} ± {m['accuracy_std']:.4f}  "
            f"bal={bal}  macroF1={m['macro_f1_mean']:.4f}  "
            f"(chance={m['majority_chance']:.4f})"
        )
    print(f"Summary written to: {args.out_dir / 'summary.json'}")
    print("INDUCTIVE_CV_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
