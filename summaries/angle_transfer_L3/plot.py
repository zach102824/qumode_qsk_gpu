"""Plot the size trend in both measured objectives."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

out=Path(__file__).resolve().parent
with (out/'means.csv').open() as f:
    rows=list(csv.DictReader(f))
fig,axes=plt.subplots(2,2,figsize=(9,6.4),sharex=True,sharey='row')
for col,budget in enumerate([0,12]):
    for method,schedule,label,color,marker in [
            ('nov3','field','Nov3','#006c68','o'),('qaoa','field','QAOA','#ad5414','s'),
            ('nov3','qaoa_like_field','Nov3, QAOA-like restriction','#54538e','^')]:
        sel=[r for r in rows if (r['method'],r['schedule'],int(r['budget']))==(method,schedule,budget)]
        sel.sort(key=lambda r:int(r['N']))
        for row,measure in enumerate(['F','error_per_spin']):
            axes[row,col].plot([int(r['N']) for r in sel],
                               [float(r[measure])*(100 if row==0 else 1) for r in sel],
                               label=label,color=color,marker=marker)
    axes[0,col].set_title(['Field predictor alone','Field predictor + 12 BFGS evaluations'][col])
    axes[1,col].set_xlabel('Number of spins')
    for ax in axes[:,col]:
        ax.set_xticks([15,18,21,24],['15','18','21','24'])
        ax.grid(alpha=.22)
axes[0,0].set_ylabel('Ground-state fidelity (%)')
axes[1,0].set_ylabel('Energy error per spin')
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
fig.suptitle('Depth 3 transfer from 6, 9 and 12 spins',fontweight='bold')
fig.text(.5,.09,'Paired instances at each size: 60, 60, 12 and 6, respectively.', ha='center', fontsize=9)
fig.tight_layout(rect=(0,.12,1,.96))
fig.savefig(out/'transfer.png',dpi=180,bbox_inches='tight')
