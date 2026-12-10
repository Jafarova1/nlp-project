"""Usage: python scripts/run.py {run|analyze} [--config configs/default.yaml]"""
import argparse
import sys
import yaml

sys.path.insert(0, "src")

ap = argparse.ArgumentParser()
ap.add_argument("stage", choices=["run", "analyze"])
ap.add_argument("--config", default="configs/default.yaml")
a = ap.parse_args()
cfg = yaml.safe_load(open(a.config))
if a.stage == "run":
    from syco.experiment import run
    run(cfg)
else:
    from syco.analysis import run_analysis
    run_analysis(cfg)
