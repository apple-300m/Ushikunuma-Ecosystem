"""Reproduce the date-level analyses of Lake Ushikunuma (14 sampling dates).
Run: python ushikunuma_analysis.py [--out outputs] [--check]
This independent reconstruction uses explicit OLS/HC3 formulas with NumPy/SciPy.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ROOT = Path(__file__).resolve().parent
C = "Cyanobacteria %"
ENV = ["Temperature", "Chl-a", C, "Phosphate", "Nitrate + nitrite", "Ammonium"]
MET = ["GPP", "ER", "GPP/ER", "GPP/Chl-a"]
GROUPS = ["Cyanobacteria", "Diatoms", "Other"]

def load_data(path: Path, raw_ammonium: bool = False) -> pd.DataFrame:
    raw = pd.read_csv(path, parse_dates=["date"])
    if len(raw) != 14 or raw["date"].duplicated().any() or raw.isna().any().any():
        raise ValueError("Expected a complete dataset of 14 distinct dates.")
    raw = raw.sort_values("date").reset_index(drop=True)
    d = pd.DataFrame({"Date": raw["date"], "Temperature": raw["temperature_degC"],
        "Chl-a": raw["chlorophyll_a_mg_m3"], "Phosphate": raw["phosphate_uM"],
        "Nitrate + nitrite": raw["nitrate_nitrite_uM"],
        "Ammonium": raw["ammonium_source_uM" if raw_ammonium else "ammonium_analysis_uM"]})
    # Original workbook multiplies titration-reading differences by 2.
    # This replicates the workbook; the physical conversion basis requires author confirmation.
    for group in ("initial", "dark", "light"):
        readings = raw[[f"{group}_reading_{i}" for i in range(1, 5)]].to_numpy(float)
        d[f"DO {group}"] = 2 * readings.mean(axis=1)
        d[f"DO {group} SE"] = 2 * readings.std(axis=1, ddof=1) / np.sqrt(4)
    d["ER"] = d["DO initial"] - d["DO dark"]
    d["NEP"] = d["DO light"] - d["DO initial"]
    d["GPP"] = d["ER"] + d["NEP"]
    for group in GROUPS:
        d[group] = raw[group.lower() + "_cells_mL"]
    total = d[GROUPS].sum(axis=1)
    if (total <= 0).any() or (d[["ER", "Chl-a"]] <= 0).any().any():
        raise ValueError("Positive denominators required.")
    for group in GROUPS:
        d[f"{group} %"] = 100 * d[group] / total
    d["GPP/ER"] = d["GPP"] / d["ER"]
    # GPP is mg O2/L/day; Chl-a is mg/m3. Convert litres to m3.
    d["GPP/Chl-a"] = 1000 * d["GPP"] / d["Chl-a"]
    return d

def check_taxon_counts(d, path):
    """Confirm pooled group abundance from two 0.1-mL counts per taxon."""
    counts = pd.read_csv(path, parse_dates=["date"])
    if counts.duplicated(["date", "workbook_taxon_label_ja"]).any():
        raise ValueError("Duplicate date/taxon records.")
    reps = ["count_replicate_1_per_0_1mL", "count_replicate_2_per_0_1mL"]
    counts["cells_mL"] = 5 * counts[reps].fillna(0).sum(axis=1)
    grouped = counts.groupby(["date","analysis_group"])["cells_mL"].sum().unstack()
    expected = d.set_index("Date")[GROUPS].rename(columns=str.lower)
    assert grouped.index.equals(expected.index)
    assert np.allclose(grouped[expected.columns], expected), "Group counts do not match taxon counts"

def pearson(d, x, y):
    result = stats.pearsonr(d[x], d[y])
    return float(result.statistic), float(result.pvalue)

def partial_pearson(x, y, z):
    X = np.column_stack([np.ones(len(z)), z])
    rx = x - X @ np.linalg.lstsq(X, x, rcond=None)[0]
    ry = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    r = float(stats.pearsonr(rx, ry).statistic)
    df = len(z) - 3  # one covariate
    t = r * np.sqrt(df / (1 - r*r))
    return r, float(2 * stats.t.sf(abs(t), df))

def correlation_table(d):
    pairs = [(e, m) for e in ENV for m in MET]
    pairs += [(C, e) for e in ENV if e != C]
    pairs += [("GPP", "ER")]
    results = [(x, y, *pearson(d, x, y)) for x, y in pairs]
    results += [(C, "GPP/Chl-a (partial, T)", *partial_pearson(
        d[C].to_numpy(), d["GPP/Chl-a"].to_numpy(), d["Temperature"].to_numpy()))]
    table = pd.DataFrame(results, columns=["Variable 1", "Variable 2", "r", "p"])
    assert len(table) == 31
    table["q"] = stats.false_discovery_control(table["p"].to_numpy(), method="bh")
    return table

def ols(y, x):
    """Ordinary least squares and HC3 inference with residual t degrees of freedom."""
    y = np.asarray(y, dtype=float)
    X = np.column_stack([np.ones(len(y)), np.asarray(x, dtype=float)])
    n, k = X.shape
    df = n - k
    if np.linalg.matrix_rank(X) != k or df <= 0:
        raise ValueError("Full-rank design with positive residual degrees of freedom required.")
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    residuals = y - X @ beta
    inv = np.linalg.inv(X.T @ X)
    mse = residuals @ residuals / df
    leverage = np.einsum("ij,jk,ik->i", X, inv, X)
    se = np.sqrt(np.diag(mse * inv))
    p = 2 * stats.t.sf(abs(beta / se), df)
    ci = np.column_stack([beta - stats.t.ppf(0.975, df)*se, beta + stats.t.ppf(0.975, df)*se])
    robust = inv @ (X.T @ ((residuals / (1 - leverage))[:, None]**2 * X)) @ inv
    hc3_se = np.sqrt(np.diag(robust))
    hc3_p = 2 * stats.t.sf(abs(beta / hc3_se), df)
    cook = (residuals**2 / (k*mse)) * leverage / (1 - leverage)**2
    r2 = 1 - residuals @ residuals / np.sum((y-y.mean())**2)
    return dict(beta=beta,se=se,p=p,ci=ci,hc3_se=hc3_se,hc3_p=hc3_p,cook=cook,
                r2=float(r2),adjusted_r2=float(1-(1-r2)*(n-1)/df),df=df)

def vif(d, predictors):
    out = []
    for v in predictors:
        other = [x for x in predictors if x != v]
        fit = ols(d[v],d[other])
        out.append(1/(1-fit["r2"]))
    return out

def regression_tables(d):
    coefficients = []; diagnostics=[]; models=[]; influence=[]; loo=[]
    for j,predictors in enumerate([["Chl-a",C],["Chl-a",C,"Temperature"]], 1):
        res = ols(d["GPP"],d[predictors])
        for k, term in enumerate(["Intercept"]+predictors):
            coefficients.append([j,term,res["beta"][k],res["se"][k],*res["ci"][k],res["p"][k],
                                 res["hc3_se"][k],res["hc3_p"][k]])
        for term,value in zip(predictors,vif(d,predictors)):
            diagnostics.append([j,term,value])
        models.append([j,res["r2"],res["adjusted_r2"],res["df"]])
        for date,cook in zip(d.Date,res["cook"]):
            influence.append([j,date,cook,cook>4/len(d)])
        for i,date in enumerate(d.Date):
            sub=d.drop(d.index[i]); fit=ols(sub["GPP"],sub[predictors]); k=predictors.index(C)+1
            loo.append([j,date,fit["beta"][k],fit["p"][k]])
    return {
        "table1_regression":pd.DataFrame(coefficients,columns=["Model","Predictor","Coefficient","SE","CI lower","CI upper","p","HC3 SE","HC3 p"]),
        "models":pd.DataFrame(models,columns=["Model","R2","Adjusted R2","Residual df"]),
        "vif":pd.DataFrame(diagnostics,columns=["Model","Predictor","VIF"]),
        "cooks_distance":pd.DataFrame(influence,columns=["Model","Date","Cook distance","Flag > 4/n"]),
        "leave_one_date_out":pd.DataFrame(loo,columns=["Model","Omitted date","Cyanobacteria coefficient","p"]),
    }

def sensitivity(d):
    rows=[]
    for x in [C, "Temperature", "Phosphate", "Nitrate + nitrite", "Ammonium", "Chl-a"]:
        corr=stats.spearmanr(d[x],d["GPP/Chl-a"])
        rows.append(["Spearman","All dates",x,float(corr.statistic),float(corr.pvalue)])
    subset=d[d.Date!=pd.Timestamp("2025-06-25")]
    for x in ["Phosphate","Nitrate + nitrite","Ammonium"]:
        rows.append(["Pearson","Omit 25 June 2025",x,*pearson(subset,x,"GPP/Chl-a")])
    for i,date in enumerate(d.Date):
        rows.append(["Pearson",f"Omit {date.date().isoformat()}",C,*pearson(d.drop(d.index[i]),C,"GPP/Chl-a")])
    return pd.DataFrame(rows,columns=["Method","Sample","Predictor of GPP/Chl-a","r or rho","p"])

def descriptive(d):
    cols=ENV+MET+["NEP"]+GROUPS+[g+" %" for g in ["Diatoms","Other"]]
    rows=[]
    for var in cols:
        v=d[var]
        rows.append([var,len(v),v.min(),v.max(),v.mean(),v.sem(),d.loc[v.idxmin(),"Date"],d.loc[v.idxmax(),"Date"]])
    return pd.DataFrame(rows,columns=["Variable","n","Minimum","Maximum","Mean","SE","Min date","Max date"])

def make_figures(d,out):
    labels={"Temperature":"Water temperature (°C)","Phosphate":"Phosphate (µM)",
        "Nitrate + nitrite":"Nitrate + nitrite (µM)","Ammonium":"Ammonium (µM)",
        "Chl-a":"Chl-a (mg m⁻³)","GPP":"GPP (mg O₂ L⁻¹ d⁻¹)",
        "ER":"ER (mg O₂ L⁻¹ d⁻¹)","NEP":"NEP (mg O₂ L⁻¹ d⁻¹)",
        "GPP/Chl-a":"GPP/Chl-a (mg O₂ mg Chl-a⁻¹ d⁻¹)",C:"Cyanobacteria (% of cells)"}
    def save(fig,name):
        fig.tight_layout(); fig.savefig(out/f"{name}.png",dpi=240,bbox_inches="tight");plt.close(fig)
    def times(ax,var):
        ax.plot(d.Date,d[var],marker="o",color="#185e80",lw=1.5)
        ax.set_ylabel(labels[var]); ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b")); ax.set_xlabel("2025")
    def scatter(ax,x,y):
        ax.scatter(d[x],d[y],color="#185e80")
        fit=stats.linregress(d[x],d[y]); xx=np.linspace(d[x].min(),d[x].max(),100)
        ax.plot(xx,fit.intercept+fit.slope*xx,color="#475569",lw=1.4)
        ax.set_xlabel(labels[x]);ax.set_ylabel(labels[y])
    fig,ax=plt.subplots(figsize=(7,3.3));times(ax,"Temperature");save(fig,"Fig2_temperature")
    fig,axs=plt.subplots(2,2,figsize=(9,6))
    for ax,var,letter in zip(axs.flat,["Phosphate","Ammonium","Nitrate + nitrite","Chl-a"],"abcd"):
        times(ax,var);ax.set_title(f"({letter})",loc="left")
    save(fig,"Fig3_nutrients_chla")
    fig,axs=plt.subplots(2,2,figsize=(9,6))
    for ax,var,letter in zip(axs.flat,["GPP","GPP/Chl-a","ER","NEP"],"abcd"):
        times(ax,var);ax.set_title(f"({letter})",loc="left")
    save(fig,"Fig4_metabolism")
    fig,axs=plt.subplots(2,2,figsize=(10,7))
    for ax,var,letter in zip(axs.flat,["Temperature","Phosphate","Ammonium","Nitrate + nitrite"],"abcd"):
        scatter(ax,var,"GPP/Chl-a");ax.set_title(f"({letter})",loc="left")
    save(fig,"Fig5_environment_productivity")
    fig,ax=plt.subplots(figsize=(6,4));scatter(ax,"GPP","ER");save(fig,"Fig6_GPP_ER")
    fig,axs=plt.subplots(2,1,figsize=(9,7),sharex=True)
    pos=np.arange(len(d))
    colors=["#258db5","#b58a38","#9ba3ad"]
    for ax,suffix,ylabel,letter in zip(axs,[""," %"],["Cells mL⁻¹","Relative cell abundance (%)"],"ab"):
        bottom=np.zeros(len(d))
        for group,color in zip(GROUPS,colors):
            vals=d[group+suffix].to_numpy();ax.bar(pos,vals,bottom=bottom,label=group,color=color);bottom+=vals
        ax.set_ylabel(ylabel);ax.set_title(f"({letter})",loc="left")
    axs[0].legend(ncol=3,frameon=False);axs[1].set_xticks(pos,d.Date.dt.strftime("%m/%d"),rotation=45,ha="right")
    save(fig,"Fig7_phytoplankton")
    fig,ax=plt.subplots(figsize=(6,4));scatter(ax,C,"GPP/Chl-a");save(fig,"Fig8_cyanobacteria_productivity")

def verify(tables,summary):
    """Compare all published table entries to their printed decimal precision."""
    def cmp(actual,ref,key,cols,tolerances):
        a=actual.set_index(key);b=ref.set_index(key)
        if not a.index.equals(b.index):
            raise AssertionError("Reference rows/order differ")
        for col,tol in zip(cols,tolerances):
            diff=np.abs(a[col].to_numpy()-b[col].to_numpy())
            if (diff>tol).any():
                idx=int(np.argmax(diff)); raise AssertionError(f"{col}: {a.index[idx]} actual {a[col].iloc[idx]} expected {b[col].iloc[idx]}")
        return len(a)*len(cols)
    ref1=pd.read_csv(ROOT/"reference/table1_reported.csv")
    ref2=pd.read_csv(ROOT/"reference/table2_reported.csv")
    n1=cmp(tables["table1_regression"],ref1,["Model","Predictor"],["Coefficient","SE","CI lower","CI upper","p"],[.0000501]*5)
    n2=cmp(tables["table2_correlations"],ref2,["Variable 1","Variable 2"],["r","p","q"],[.0005001,.00000501,.00000501])
    assert summary["positive_NEP_dates"]==14
    for k,v,tol in [("ER_GPP_intercept",.1654,.00005),("ER_GPP_slope",.2597,.00005),("ER_GPP_R2",.365,.0005),("threshold_GPP",.22,.005)]:
        assert abs(summary[k]-v)<tol,(k,summary[k],v)
    return f"PASS: Table 1: {n1} values; Table 2: {n2} values; 14 positive NEP dates and GPP–ER regression/threshold."

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=ROOT/"data/observations.csv")
    parser.add_argument("--out",type=Path,default=ROOT/"outputs")
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--raw-ammonium",action="store_true",help="Use source 0 µM instead of manuscript 0.01 µM on 10 Oct (alternative sensitivity only).")
    args=parser.parse_args()
    if args.check and args.raw_ammonium: parser.error("--check applies to the manuscript-reproduction data only")
    args.out.mkdir(parents=True,exist_ok=True)
    d=load_data(args.data,args.raw_ammonium)
    fit=stats.linregress(d.GPP,d.ER)
    summary={"n":len(d),"positive_NEP_dates":int((d.NEP>0).sum()),"ER_GPP_intercept":float(fit.intercept),
             "ER_GPP_slope":float(fit.slope),"ER_GPP_R2":float(fit.rvalue**2),"threshold_GPP":float(fit.intercept/(1-fit.slope)),
             "input_ammonium":"source" if args.raw_ammonium else "manuscript"}
    tables={"date_level_derived":d,"descriptive":descriptive(d),"table2_correlations":correlation_table(d),
            **regression_tables(d),"sensitivity":sensitivity(d)}
    for name,table in tables.items(): table.to_csv(args.out/f"{name}.csv",index=False, date_format="%Y-%m-%d")
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    make_figures(d,args.out)
    if args.check:
        check_taxon_counts(d, ROOT/"data/taxon_counts.csv")
        message=verify(tables,summary) + " Taxon-level group abundances also verified."
        (args.out/"validation.txt").write_text(message+"\n",encoding="utf-8")
        print(message)
    print("Analysis complete:",args.out)
if __name__=="__main__":
    main()
