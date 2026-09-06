"""CareerCast CLI — predict, recommend, gap-report."""
from __future__ import annotations
import argparse
import json
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="careercast",
        description="CareerCast CLI — career prediction and skill-gap analysis",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pred = sub.add_parser("predict", help="Predict top career from skills")
    p_pred.add_argument("--skills", required=True, help="Comma-separated skills")
    p_pred.add_argument("--degree", default="B.Tech")
    p_pred.add_argument("--experience", type=float, default=0.0)
    p_pred.add_argument("--top-k", type=int, default=5)

    p_gap = sub.add_parser("gap", help="Skill-gap report for a target career")
    p_gap.add_argument("--skills", required=True)
    p_gap.add_argument("--career", required=True, help="Target career domain")
    p_gap.add_argument("--degree", default="B.Tech")
    p_gap.add_argument("--experience", type=float, default=0.0)

    p_ver = sub.add_parser("version", help="Show package version")

    args = parser.parse_args(argv)

    if args.cmd == "version":
        from careercast import __version__
        print(__version__)
        return 0

    from ml.predict import predict_career
    from ml.skill_gap import analyze_skill_gap, build_learning_roadmap

    if args.cmd == "predict":
        result = predict_career(
            skills=args.skills,
            degree=args.degree,
            experience=args.experience,
            top_k=args.top_k,
        )
        print(json.dumps(result, indent=2, default=str))
        return 0

    if args.cmd == "gap":
        pred = predict_career(
            skills=args.skills,
            degree=args.degree,
            experience=args.experience,
            top_k=5,
        )
        user_skills = pred.get("user_skills") or [
            s.strip() for s in args.skills.replace(";", ",").split(",") if s.strip()
        ]
        gap = analyze_skill_gap(user_skills, args.career)
        try:
            roadmap = build_learning_roadmap(user_skills, args.career)
        except Exception:
            roadmap = {}
        out = {
            "target_career": args.career,
            "skill_gap": gap,
            "roadmap": roadmap,
            "ranking_context": pred.get("top_careers", []),
        }
        print(json.dumps(out, indent=2, default=str))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
