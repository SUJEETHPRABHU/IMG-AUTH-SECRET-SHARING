"""Unified IMG AUTH PROJECT CLI: original baseline or lossless architecture."""
import argparse, json
from pathlib import Path
from baselines import original, lossless


def main():
    p=argparse.ArgumentParser(description="IMG AUTH PROJECT unified runner")
    sub=p.add_subparsers(dest="mode",required=True)
    a=sub.add_parser("original",help="Run the preserved Phase 1 threshold/Rule150/Shamir baseline")
    a.add_argument("input"); a.add_argument("--threshold",type=int,default=128)
    a.add_argument("--shares",type=int,default=5); a.add_argument("--threshold-shares",type=int,default=3)
    a.add_argument("--output-dir",default="output")
    b=sub.add_parser("lossless",help="Encrypt exact input bytes and Shamir-share AES key")
    b.add_argument("input"); b.add_argument("--shares",type=int,default=5); b.add_argument("--threshold-shares",type=int,default=3)
    b.add_argument("--output-dir",default="output")
    r=sub.add_parser("recover",help="Recover lossless image from share files")
    r.add_argument("shares",nargs="+"); r.add_argument("--output",default="output/recovered_image")
    args=p.parse_args()
    if args.mode=="original": report=original.run(args.input,args.threshold,args.shares,args.threshold_shares,args.output_dir)
    elif args.mode=="lossless": report=lossless.create_shares(args.input,args.output_dir,args.shares,args.threshold_shares)
    else: report=lossless.recover_image(args.shares,args.output)
    print(json.dumps(report,indent=2))

if __name__=="__main__": main()
