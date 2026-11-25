import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


COLORS = {"SFT":"#656971","DPO-A":"#12619a","Hinge-A":"#be5b21","IPO-A":"#188362","SimPO-A":"#7847a0",
          "DPO-S":"#b34451","DPO-N":"#3196a1","DPO-AG":"#966321","DPO-R":"#9b5080"}
OBJECTIVES = ("DPO-A","Hinge-A","IPO-A","SimPO-A")
OPTIMIZERS = ("DPO-A","DPO-S","DPO-N","DPO-AG","DPO-R")


def series(records,cid,split,metric):
    rows = [r for r in records if r["config_id"]==cid and r["split"]==split and r.get(metric) is not None]
    steps = sorted({r["step"] for r in rows})
    groups = [[r[metric] for r in rows if r["step"]==s] for s in steps]
    return np.asarray(steps), np.asarray([np.mean(v) for v in groups]), np.asarray([np.std(v,ddof=1) if len(v)>1 else 0 for v in groups])


def save(fig,root,name):
    for ext in ("png","pdf"):
        metadata = {"CreationDate": None, "ModDate": None} if ext == "pdf" else {}
        fig.savefig(root/(name+"."+ext),dpi=200,bbox_inches="tight",facecolor="white",metadata=metadata)
    plt.close(fig)


def figures(root,curves,candidates,selection):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.grid":True,"grid.alpha":0.20,"axes.axisbelow":True,"figure.dpi":110,"pdf.fonttype":42})
    fig,axes=plt.subplots(4,2,figsize=(11.4,12),layout="constrained")
    for (left,right),cid in zip(axes,OBJECTIVES):
        if cid not in selection["methods"]:
            continue
        beta=selection["methods"][cid]["beta"]
        gamma=selection["methods"][cid]["gamma"]
        sequence=cid in ("DPO-A","Hinge-A")
        unit="nats" if sequence else "nats/token"
        observed=[r[q] for r in curves if r["config_id"]==cid for q in ("h_p25","h_p90") if r.get(q) is not None]
        span=10 if sequence else 0.5
        x=np.linspace(min([-span,*observed]),max([1.4*span,*observed]),400)
        if cid=="DPO-A":
            derivative=-beta/(1+np.exp(np.clip(beta*x,-80,80)))
        elif cid=="Hinge-A":
            derivative=np.where(beta*x<1,-beta,0.0)
        elif cid=="IPO-A":
            derivative=2*(x-1/(2*beta))
        else:
            derivative=-beta/(1+np.exp(np.clip(beta*x-gamma,-80,80)))
        left.plot(x,derivative,color=COLORS[cid],lw=2)
        left.axhline(0,color="#777777",lw=0.6)
        left.set(title=cid+"   theoretical derivative",xlabel=f"Objective margin ({unit})",ylabel="d loss / d margin")
        for split,color in (("probe","#225c8d"),("validation","#c05b2b")):
            steps,med,_=series(curves,cid,split,"h_median")
            _,lo,_=series(curves,cid,split,"h_p25")
            _,hi,_=series(curves,cid,split,"h_p75")
            _,p90,_=series(curves,cid,split,"h_p90")
            right.fill_between(steps,lo,hi,color=color,alpha=0.16)
            right.plot(steps,med,color=color,marker="o",ms=3,label=split)
            right.plot(steps,p90,color=color,ls="--",lw=1.1)
        if cid in ("Hinge-A","IPO-A"):
            threshold=1/beta if cid=="Hinge-A" else 1/(2*beta)
            right.axhline(threshold,color="#666666",ls=":",lw=1)
        right.set(title=cid+"   observed margins",xlabel="Optimizer updates",ylabel=f"Margin ({unit})")
    axes[0,1].legend(frameon=False,loc="best")
    fig.suptitle("Objective derivatives and observed margins\nMedian, interquartile range and dashed 90th percentile averaged across seeds",fontsize=14)
    save(fig,root,"figure1_objectives")

    fig,axes=plt.subplots(2,2,figsize=(12,8.6))
    metrics=[("probe","accuracy","Training probe","Ranking accuracy (%)",100),
             ("validation","accuracy","Validation","Ranking accuracy (%)",100),
             ("validation","chosen_ref_change","Chosen responses","Change from Base (nats/token)",1),
             ("validation","rejected_ref_change","Rejected responses","Change from Base (nats/token)",1)]
    for ax,(split,metric,title,ylabel,factor) in zip(axes.flat,metrics):
        for cid in COLORS:
            steps,mean,_=series(curves,cid,split,metric)
            if len(steps):
                ax.plot(steps,factor*mean,color=COLORS[cid],marker="o",ms=3,lw=1.5,label=cid)
        if metric=="accuracy":
            base=next(r[metric] for r in curves if r["split"]==split and r["step"]==0)
            ax.axhline(base*factor,color="#505050",ls=":",lw=1,label="Base")
        else:
            ax.axhline(0,color="#505050",ls=":",lw=1)
        ax.set(title=title,xlabel="Optimizer updates",ylabel=ylabel)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",ncol=5,frameon=False)
    fig.suptitle("Preference ranking and response log probabilities across three seeds",fontsize=15)
    fig.tight_layout(rect=(0,0.08,1,0.95))
    save(fig,root,"figure2_ranking")

    fig,(left,right)=plt.subplots(1,2,figsize=(12.5,5))
    for cid in OPTIMIZERS:
        steps,mean,sd=series(curves,cid,"probe","loss")
        if len(steps):
            left.plot(steps,mean,label=cid,color=COLORS[cid],marker="o",ms=4)
            left.fill_between(steps,mean-sd,mean+sd,color=COLORS[cid],alpha=0.15)
        valid=sorted([r for r in candidates if r["config_id"]==cid and r["valid"]],key=lambda r:r["lr"])
        if valid:
            right.plot([r["lr"] for r in valid],[r["loss"] for r in valid],color=COLORS[cid],marker="o",ms=4)
            winner=next((r for r in valid if r["path"]==selection["methods"].get(cid,{}).get("source")),None)
            if winner:
                right.scatter([winner["lr"]],[winner["loss"]],s=130,facecolors="none",edgecolors=COLORS[cid],lw=1.7,zorder=3)
    left.set(title="Formal training, three-seed mean ± SD",xlabel="Optimizer updates",ylabel="Training-probe DPO loss")
    right.set(title="Seed 11, after 64 updates",xlabel="Learning rate",ylabel="Validation DPO loss",xscale="log")
    handles,labels=left.get_legend_handles_labels()
    handles.append(Line2D([],[],marker="o",markerfacecolor="none",markeredgecolor="#222222",ls="none",ms=10))
    fig.legend(handles,labels+["Selected by ranking accuracy"],loc="lower center",frameon=False,ncol=3)
    fig.suptitle("DPO optimizer comparison",fontsize=15)
    fig.tight_layout(rect=(0,0.13,1,0.95))
    save(fig,root,"figure3_optimizers")
