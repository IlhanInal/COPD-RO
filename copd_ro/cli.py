"""Command-line interface for COPD-RO."""

import argparse
from .config import COPDROConfig
from .pipeline import run_benchmark


def build_parser():
    parser = argparse.ArgumentParser(
        prog="copd-ro",
        description="COPD-RO: Literature-calibrated COPD exacerbation simulator and leakage-audited benchmark.",
    )
    parser.add_argument("--n-patients", type=int, default=1500, help="Number of simulated patients (default: 1500).")
    parser.add_argument("--n-days", type=int, default=365, help="Follow-up days per patient (default: 365).")
    parser.add_argument("--seed", type=int, default=42, help="Primary random seed (default: 42).")
    parser.add_argument("--missing-scale", type=float, default=1.0, help="Missingness multiplier (default: 1.0).")
    parser.add_argument("--sudden-prob", type=float, default=0.04, help="Prodrome-free sudden-onset share (default: 0.04).")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto", help="XGBoost device (default: auto).")
    parser.add_argument("--output-dir", type=str, default="./copd_ro_outputs", help="Output directory.")
    parser.add_argument(
        "--quick", action="store_true",
        help="Run a fast verification preset (250 patients, 2 seeds, reduced CV/bootstrap) completing in ~1-2 min.",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.quick:
        cfg = COPDROConfig(
            n_patients=min(args.n_patients, 250) if args.n_patients == 1500 else args.n_patients,
            n_days=args.n_days,
            seed=args.seed,
            multi_seeds=[args.seed, args.seed + 1],
            missing_scale=args.missing_scale,
            sudden_prob=args.sudden_prob,
            n_bootstrap=50,
            shap_sample_size=1000,
            device=args.device,
            output_dir=args.output_dir,
            quick_mode=True,
        )
    else:
        cfg = COPDROConfig(
            n_patients=args.n_patients,
            n_days=args.n_days,
            seed=args.seed,
            multi_seeds=[args.seed + k for k in range(5)],
            missing_scale=args.missing_scale,
            sudden_prob=args.sudden_prob,
            device=args.device,
            output_dir=args.output_dir,
            quick_mode=False,
        )
    run_benchmark(cfg)


if __name__ == "__main__":
    main()
