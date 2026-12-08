"""Prepare checksum-verified data inside an initialized reproduction workspace."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from triage.reproduction_data import prepare

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-dir',type=Path)
    args=parser.parse_args()
    prepare(ROOT,args.archive_dir)
