"""Reproduce the nine article figures, five SI figures and numeric table panels."""
from pathlib import Path
import argparse
import csv
import json
import subprocess
import sys
import os
import shutil

ROOT = Path(__file__).resolve().parents[1]
W = ROOT/"docs/analysis/wrr_rerun"
DATA = ROOT/"data"
FIGURES = {
 "1": "fig_workflow_diagnosis","2":"fig02_setup","3":"fig_heatmap_h_q",
 "4":"fig_convergence","5":"fig05_anomaly_profiles","6":"merged_fig06_metrics",
 "7":"fig_position_geometry","8":"fig_measurement_noise","9":"fig9_ablation_scatter","S1":"fig_si_fr_settings",
 "S2":"fig_si_baseline_settings","S3":"fig_si_nsga_settings","S4":"fig_si_nsga_search",
 "S5":"fig_diagnostic_spread"}
TAGS = {"forwardMetricsTable":"Table2","baselineTable":"Table3","windowTable":"TableS2",
        "frSensitivityRows":"TableS5","costToleranceRows":"TableS6","tvTableRows":"TableS7",
        "scoresTable":"TableS8","gaussianMatrix":"TableS9"}


def invoke(script,*args):
    subprocess.run([sys.executable,"-B",str(script),*map(str,args)],cwd=ROOT,check=True)


def numeric(cell):
    import re
    token=cell.split("~")[0].replace("$","").replace(r"\mathbf{","").replace(r"\times10^{","e").replace("}","")
    return float(token)


def write_table(path, name, raw):
    """Keep table labels attached to numeric cells. Paired metrics occupy separate columns."""
    cases=[family+"_"+scale for family in ("gaussian","square") for scale in ("flat","standard","sharp","extreme")]
    labels=["rmse","mae","NSE","KGE"]
    values=[[numeric(v) for v in row] for row in raw]
    result=[]
    if name=="Table2":
        header=["variable","window","unit",*labels]
        for row,(v,w) in zip(values,[(v,w) for v in ("h","Q") for w in ("full","pm3sigma")],strict=True):
            result.append([v,w,"m" if v=="h" else "m3/s",*row])
    elif name=="Table3":
        header=["method","case","seed",*labels,"first_max_error_m","peak_abs_error"]
        result=[["FR-PINN","gaussian_standard",42,*values[0]]]
    elif name=="TableS2":
        header=["window",*[v+"_"+k for v in ("h","Q") for k in labels]]
        result=[[key,*row] for key,row in zip(("full","pm3sigma","pm5sigma","fixed_3000_6000"),values,strict=True)]
    elif name=="TableS5":
        header=["parameter","case","value","NSE","peak_relative_error"]
        params=[("kernel",["g_standard","s_standard"],[1,5,10,20]),
                ("alpha",["g_sharp","s_sharp"],[0,.15,.25,.35]),
                ("smoothing",["g_flat","s_flat"],[200,300,400]),
                ("tv",["g_standard","g_flat"],[0,.005,.05])]
        entries=[(p,c,x) for p,cs,x in params for c in cs]
        for (p,c,x),row in zip(entries,values,strict=True):
            assert len(row)==2*len(x)
            result.extend([[p,c,k,*row[j*2:j*2+2]] for j,k in enumerate(x)])
    elif name in ("TableS6","TableS7","TableS9"):
        first,second,levels,x,y={
          "TableS6":("case","delta_percent",[0,5,10,20],cases,"peak_relative_error"),
          "TableS7":("case","lambda_tv",[5,10,20],cases[2:4]+cases[6:],"first_max_error_m"),
          "TableS9":("amplitude","sigma_m",[20,100,300,1000],[.02,.05,.08,.12],"width_ratio")
        }[name]
        header=[first,second,"first_max_error_m" if name=="TableS9" else "NSE",y]
        for c,row in zip(x,values,strict=True):
            assert len(row)==2*len(levels)
            result.extend([[c,k,*row[j*2:j*2+2]] for j,k in enumerate(levels)])
    elif name=="TableS8":
        header=["case","method","NSE","KGE","RMSE_x1000","amplitude_accuracy","abs_location_error_m"]
        order=[(c,m) for c in cases+["mean"] for m in ("FR-PINN","4D-Var","ES-MDA","NSGA-II")]
        result=[[c,m,*row] for (c,m),row in zip(order,values,strict=True)]
    else:
        raise KeyError(name)
    with (path/(name+".csv")).open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(header)
        for row in result:
            assert len(row)==len(header)
            writer.writerow(row)

def main(out, choices):
    out=out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    os.environ["MPLBACKEND"]="Agg"
    rest=[key for key in choices if key not in ("2","5")]
    if len(rest)<len(choices):
        invoke(ROOT/"scripts/plot_setup.py",out/"setup")
    # Matplotlib caches text extents between styles. Use clean processes for
    # the geometry, ablation and NSGA-II history panels, whether selected alone or in a set.
    isolated={"7","8","9","S4"}
    for key in rest:
        if key in isolated:
            invoke(W/"paper_figures.py",out/("panel"+key),"--data",DATA,"--figures",key)
    group=[k for k in rest if k not in isolated]
    if group:
        invoke(W/"paper_figures.py",out/"analysis","--data",DATA,"--figures",*group)
    for key in choices:
        source=out/("setup" if key in ("2","5") else "panel"+key if key in isolated else "analysis")/(FIGURES[key]+".pdf")
        shutil.copyfile(source,out/("Figure"+key+".pdf"))
    sys.path.insert(0,str(W))
    from paper_tables import render
    values=render(DATA,grouped=True)
    for key, name in TAGS.items():
        write_table(out,name,values[key])
    with (DATA/"grid_convergence.csv").open() as f,(out/"Table1.csv").open("w",newline="") as dest:
        writer=csv.writer(dest)
        writer.writerow(["cells","dx_m","depth_error_percent","unit_discharge_error_percent"])
        for row in csv.DictReader(f):
            writer.writerow([row["cells"],float(row["dx_m"]),round(float(row["depth_error_percent"]),3),
                             round(float(row["unit_discharge_error_percent"]),3)])
    from collect import audit
    with (out/"Table4.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["case","peak_increment","sigma_m","square_start_km","square_end_km","width_m"])
        for case,a,sigma in audit.CASES:
            writer.writerow([case,a,sigma,(4200-2*sigma)/1000,(4200+2*sigma)/1000,4*sigma])
    for name in ("S1","S3","S4"):
        shutil.copyfile(DATA/("Table"+name+".tex"),out/("Table"+name+".tex"))
    from supplement_checks import smoothing,noise,table
    for name,func in (("S10",smoothing),("S11",noise)):
        _,summary=func()
        for row in summary:
            for key,v in row.items():
                if isinstance(v,float):
                    row[key]=format(v, ".1f" if key in ("center_error_m","peak_error_pct") else ".3f")
        table(out/("Table"+name+".csv"),summary)
    print("Reproduced",len(choices),"figures, twelve numeric tables and three definition tables in",out)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",type=Path)
    ap.add_argument("--figures",nargs="+",choices=tuple(FIGURES),default=list(FIGURES))
    opt=ap.parse_args()
    main(opt.out,opt.figures)
