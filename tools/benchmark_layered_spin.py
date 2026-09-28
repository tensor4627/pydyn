"""Fresh-process spin-path timing on the deterministic small validation fixture.

Use a GPU compute node. Alternate auto/device in five processes each on one GPU.
EMT-containing SpinNVT/NPT results are not large GPU production benchmarks.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time


def digest(path):
    with Path(path).open('rb') as handle:
        checksum = hashlib.sha256()
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            checksum.update(block)
        return checksum.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ensemble',choices=('tspin_nve','tspin_nvt','llg','spin_nvt','spin_npt'),required=True)
    parser.add_argument('--fixture', choices=('bulk32','pair'), default='bulk32')
    parser.add_argument('--backend',choices=('auto','device'),required=True)
    parser.add_argument('--warmup',type=int,default=20)
    parser.add_argument('--steps',type=int,default=200)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.warmup<0 or args.steps<1:parser.error('Require warmup >= 0 and steps > 0')
    import cupy as cp
    import numpy as np
    import torch
    import pydyn
    from tools._spin_fixture import make
    root=Path(__file__).resolve().parents[1]
    if Path(pydyn.__file__).resolve().parent!=root/'pydyn':
        raise RuntimeError('Imported package differs from benchmark checkout')
    sim=make(args.ensemble,pair=args.fixture=="pair")
    provider_calls={}
    registry=sim.ensemble.force_evaluator.registry
    providers={id(p):p for p in [registry.default_model,*registry._providers.values()] if p is not None}
    for provider in providers.values():
        name=type(provider).__name__
        original=provider.begin_compute
        def count(*a,_original=original,_name=name,**kw):
            result=_original(*a,**kw)
            if result[1]:provider_calls[_name]=provider_calls.get(_name,0)+1
            return result
        provider.begin_compute=count
    report=sim.prepare(backend=args.backend)
    hybrid=getattr(sim._execution_plan,'hybrid_execution',None)
    if args.backend=='device' and (report['execution_type']!='hybrid' or hybrid is None):
        raise RuntimeError('Missing requested hybrid route: '+repr(report))
    cp.random.seed(441)
    sim.run(args.warmup)
    cp.cuda.runtime.deviceSynchronize()
    before=dict(provider_calls)
    boundaries=dict(hybrid.counts) if hybrid else {}
    instructions=hybrid.program.instruction_dispatches if hybrid else 0
    start=time.perf_counter()
    sim.run(args.steps)
    cp.cuda.runtime.deviceSynchronize()
    elapsed=time.perf_counter()-start
    args.output.parent.mkdir(parents=True,exist_ok=True)
    arrays={key:cp.asnumpy(getattr(sim.state,key)) for key in ('r','p','box')}
    arrays.update({name+'.'+key:cp.asnumpy(value) for name,ext in sim.state.iter_extensions()
                   for key,value in vars(ext).items() if isinstance(value,cp.ndarray)})
    np.savez(args.output.with_suffix('.state.npz'),**arrays)
    import subprocess
    paths=[*list((root/'pydyn/dynamics').rglob('*.py')),*list((root/'pydyn/dynamics').glob('*.so')),
           root/'tools/_spin_fixture.py',Path(__file__)]
    result=dict(ensemble=args.ensemble,backend=args.backend,ms_per_step=1000*elapsed/args.steps,
        steps=args.steps,warmup=args.warmup,atoms=sim.state.N,temperature=300.,dt=sim.dt,
        preparation=report,provider_evaluations={k:v-before.get(k,0) for k,v in provider_calls.items()},
        python_boundaries={k:v-boundaries.get(k,0) for k,v in hybrid.counts.items()} if hybrid else None,
        native_instruction_dispatches=hybrid.program.instruction_dispatches-instructions if hybrid else 0,
        device=torch.cuda.get_device_name(),device_uuid=str(torch.cuda.get_device_properties(0).uuid),
        cupy=cp.__version__,torch=torch.__version__,commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
        package_root=str(root/'pydyn'),sha256={str(p):digest(p) for p in paths},
        fixture=f'{sim.state.N} Cu sites ({args.fixture}); Heisenberg/Landau; SpinNVT/NPT atomic forces use ASE EMT; no sampling',
        measurement='Wall time; synchronization only at timed interval boundaries; no probes')
    args.output.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
