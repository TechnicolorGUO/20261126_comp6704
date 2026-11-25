import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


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
    checkpoints=sorted({r["step"] for r in curves})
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
        right.set(title=cid+"   observed margins",xlabel="Optimizer updates",ylabel=f"Margin ({unit})",xticks=checkpoints)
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
        ax.set(title=title,xlabel="Optimizer updates",ylabel=ylabel,xticks=checkpoints)
    lower_limits=[ax.get_ylim() for ax in axes[1]]
    for ax in axes[1]:
        ax.set_ylim(min(x[0] for x in lower_limits),max(x[1] for x in lower_limits))
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",ncol=5,frameon=False)
    fig.suptitle("Preference ranking and response log probabilities across three seeds",fontsize=15)
    fig.tight_layout(rect=(0,0.08,1,0.95))
    save(fig,root,"figure2_ranking")

    fig=plt.figure(figsize=(12.5,5.4))
    grid=fig.add_gridspec(2,2,height_ratios=(0.36,0.64),width_ratios=(1,1.04),
                          left=0.08,right=0.98,bottom=0.23,top=0.84,wspace=0.27,hspace=0.10)
    left=fig.add_subplot(grid[:,0])
    losses=sorted(r["loss"] for r in candidates if r["config_id"] in OPTIMIZERS and r["valid"])
    # Split at an observed multiplicative gap; keep every learning rate and every measured loss visible.
    positive=np.asarray(losses)
    ratios=positive[1:]/np.maximum(positive[:-1],1e-12)
    cut=int(np.argmax(ratios))+1 if len(ratios) else 0
    broken=bool(cut and ratios[cut-1]>5 and cut>=3)
    if broken:
        upper=fig.add_subplot(grid[0,1])
        lower=fig.add_subplot(grid[1,1],sharex=upper)
        right_axes=[lower,upper]
    else:
        lower=fig.add_subplot(grid[:,1])
        right_axes=[lower]
    markers=dict(zip(OPTIMIZERS,("o","s","^","D","v")))
    styles=dict(zip(OPTIMIZERS,("-","--","-.",":","-")))
    for cid in OPTIMIZERS:
        steps,mean,sd=series(curves,cid,"probe","loss")
        if len(steps):
            left.plot(steps,mean,label=cid,color=COLORS[cid],marker=markers[cid],ls=styles[cid],ms=4)
            left.fill_between(steps,mean-sd,mean+sd,color=COLORS[cid],alpha=0.15)
        valid=sorted([r for r in candidates if r["config_id"]==cid and r["valid"]],key=lambda r:r["lr"])
        if valid:
            winner=next((r for r in valid if r["path"]==selection["methods"].get(cid,{}).get("source")),None)
            for ax in right_axes:
                ax.plot([r["lr"] for r in valid],[r["loss"] for r in valid],color=COLORS[cid],
                        marker=markers[cid],ls=styles[cid],ms=4)
                if winner:
                    ax.scatter([winner["lr"]],[winner["loss"]],s=145,facecolors="none",edgecolors=COLORS[cid],lw=1.4,zorder=3)
    left.set(title="Formal training, three-seed mean ± SD",xlabel="Optimizer updates",ylabel="Training-probe DPO loss",xticks=checkpoints)
    lower.set(xlabel="Learning rate",ylabel="Validation DPO loss",xscale="log")
    if broken:
        low_min,low_max=losses[0],losses[cut-1]
        high_min,high_max=losses[cut],losses[-1]
        low_pad=max(0.08*(low_max-low_min),0.01)
        high_pad=max(0.08*(high_max-high_min),0.5)
        lower.set_ylim(low_min-low_pad,low_max+low_pad)
        upper.set_ylim(high_min-high_pad,high_max+high_pad)
        upper.yaxis.set_major_locator(MaxNLocator(nbins=3))
        upper.spines["bottom"].set_visible(False)
        upper.tick_params(axis="x",which="both",bottom=False,labelbottom=False)
        for ax,y in ((upper,0),(lower,1)):
            ax.plot([-0.014,0.014],[y-0.023,y+0.023],transform=ax.transAxes,color="black",lw=1,clip_on=False)
        upper.set_title("Seed 11, after 64 updates")
    else:
        lower.set_title("Seed 11, after 64 updates")
    handles,labels=left.get_legend_handles_labels()
    handles.append(Line2D([],[],marker="o",markerfacecolor="none",markeredgecolor="#222222",ls="none",ms=10))
    fig.legend(handles,labels+["Selected by ranking accuracy"],loc="lower center",frameon=False,ncol=3)
    fig.suptitle("DPO optimizer comparison",fontsize=15)
    save(fig,root,"figure3_optimizers")
