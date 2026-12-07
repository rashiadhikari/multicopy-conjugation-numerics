"""Command line replacement for both legacy coherent SDP scripts."""
import argparse
import json
from schur_data import build_schur_data, wrapped_shape
from coherent_models import build_coherent_primal, estimate_coherent_resources
from solver_common import run_model, write_result


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("d","k","ell"):
        p.add_argument("--"+key,type=int,required=True)
    p.add_argument("--mode",choices=("all","wrapped","antisymmetric"),default="all")
    p.add_argument("--solver",choices=("CLARABEL","SCS"),default="CLARABEL")
    p.add_argument("--tolerance",type=float,default=1e-9)
    p.add_argument("--acceptance-tolerance",type=float,default=2e-6)
    p.add_argument("--max-iterations",type=int)
    p.add_argument("--output","--json",dest="output")
    p.add_argument("--force",action="store_true")
    p.add_argument("--verbose",action="store_true")
    p.add_argument("--estimate-only",action="store_true")
    p.add_argument("--allow-large",action="store_true")
    return p


def active_shapes(data,mode):
    if mode=="all": return None
    if mode=="wrapped": return (wrapped_shape(data.N,data.d),)
    if data.N>data.d:
        raise ValueError("Antisymmetric sector exists only when k+ell <= d")
    return ((1,)*data.N,)


def main(argv=None):
    p=parser();args=p.parse_args(argv)
    try:
        data=build_schur_data(args.d,args.k,args.ell,max_sector_dimension=None if args.allow_large else 400)
        active=active_shapes(data,args.mode)
        if args.estimate_only:
            print(json.dumps(estimate_coherent_resources(data,active),indent=2));return 0
        model=build_coherent_primal(data,active,allow_large=args.allow_large)
        result=run_model(model,data,mode=args.mode,solver=args.solver,tolerance=args.tolerance,
                         acceptance_tolerance=args.acceptance_tolerance,max_iterations=args.max_iterations,
                         verbose=args.verbose)
        output=args.output or f"results/d{args.d}_k{args.k}_ell{args.ell}_coherent_{args.mode}_{args.solver}.json"
        write_result(result,output,force=args.force)
        print(json.dumps({"output":output,"status":result["status"],"objective_value":result["objective_value"],
                          "validation_passed":result["diagnostics"]["validation_passed"]},indent=2))
        return 0 if result["diagnostics"]["validation_passed"] else 2
    except (ValueError,FileExistsError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    raise SystemExit(main())
