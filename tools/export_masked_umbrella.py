"""Export the PyDyn masked_pairs_v1 mean-distance umbrella TorchScript model."""
import argparse
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--center',type=float,required=True,help='Angstrom')
    parser.add_argument('--stiffness',type=float,required=True,help='eV/Angstrom^2')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    import torch
    from pydyn.sampling.masked import MaskedMeanDistanceUmbrella
    model=torch.jit.script(MaskedMeanDistanceUmbrella(args.center,args.stiffness))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    torch.jit.save(model,str(args.output))


if __name__=='__main__':
    main()
