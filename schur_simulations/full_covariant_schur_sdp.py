"""Unrestricted full covariant primal or independent physical dual, IP:OF."""
import json
from coherent_lambda_sdp import parser
from schur_data import build_schur_data
from full_models import build_full_primal,build_full_dual,estimate_full_resources
from solver_common import run_model,write_result


def main(argv=None):
    p=parser();p.description=__doc__
    p.add_argument("--formulation",choices=("full_primal","full_dual"),default="full_primal")
    args=p.parse_args(argv)
    try:
        if args.mode!="all": raise ValueError("Full problems require --mode all")
        data=build_schur_data(args.d,args.k,args.ell,max_sector_dimension=None if args.allow_large else 400)
        if args.estimate_only:
            print(json.dumps(estimate_full_resources(data,args.formulation),indent=2));return 0
        builder=build_full_primal if args.formulation=="full_primal" else build_full_dual
        result=run_model(builder(data,allow_large=args.allow_large),data,solver=args.solver,
                         tolerance=args.tolerance,acceptance_tolerance=args.acceptance_tolerance,
                         max_iterations=args.max_iterations,verbose=args.verbose)
        output=args.output or f"results/d{args.d}_k{args.k}_ell{args.ell}_{args.formulation}_{args.solver}.json"
        write_result(result,output,force=args.force)
        print(json.dumps({"output":output,"status":result["status"],"objective_value":result["objective_value"],
                          "validation_passed":result["diagnostics"]["validation_passed"]},indent=2))
        return 0 if result["diagnostics"]["validation_passed"] else 2
    except (ValueError,FileExistsError) as exc: p.error(str(exc))


if __name__=="__main__":
    raise SystemExit(main())
