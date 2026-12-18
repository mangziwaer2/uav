"""Point measurements, GP warnings, equivalent fields and feasible forks."""
import argparse
import subprocess
import sys

from .io import ROOT


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    run = commands.add_parser('contours', help='new matched navigation trial')
    run.add_argument('run_id')
    run.add_argument('--stage', required=True, choices=['prepare','numeric','guided','audit','render','previous'])
    delay = commands.add_parser('delay', help='matched 0, 1 and 2 second planning delays')
    delay.add_argument('run_id')
    delay.add_argument('--stage', required=True, choices=['prepare','numeric','audit','render'])
    review = commands.add_parser('contour-review', help='replay and evaluate recorded flights')
    review.add_argument('source')
    review.add_argument('run_id')
    review.add_argument('--stage', required=True, choices=['render','memory','compare'])
    commands.add_parser('gp-review', help='evaluate archived GP forecasts and location priors').add_argument('run_id')
    commands.add_parser('check', help='run all active tests')
    args = parser.parse_args(argv)
    if args.command=='check':
        raise SystemExit(subprocess.call([sys.executable,'-B','-m','pytest','-q','-p','no:cacheprovider'],cwd=ROOT))
    if args.command=='contours':
        from . import contour_trial
        return contour_trial.run(args.run_id,args.stage)
    if args.command=='delay':
        from . import delay_trial
        return delay_trial.run(args.run_id,args.stage)
    if args.command=='contour-review':
        from . import contour_review
        return contour_review.run(args.source,args.run_id,args.stage)
    from . import gp_review
    return gp_review.run(args.run_id)
