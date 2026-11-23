"""Match pulse time and stress test an unmodeled detector error."""
import json

import numpy as np

from ..models.readout_effects import assignment
from .xy_readout_compile import DIR
from .xy_readout_forecast import draw


def main():
    out={}
    with np.load(DIR/'outcome_prepared_1_q8.npz') as g, np.load(
            DIR/'outcome_prepared_fold3_q8.npz') as folded, np.load(
            DIR/'outcome_prepared_2_q8.npz') as doubled:
        a = {key:g[key] for key in g.files}
        for eq,label,scale,w in [(folded,'physical_fold',44.46760839/29.18873385,(1.5,-.5)),
                                 (doubled,'rate_scaling',1.,(2.,-1.))]:
            variants={}
            for model in ('raw','ridge_0.03','ridge_0.1'):
                blocks=[a['p'],eq['p']]
                scores=[a[model],eq[model]]
                variants[model]={'equal_shots':draw(blocks,scores,w,8192),
                                'equal_time':draw(blocks,scores,w,8192,[1.,scale])}
                D=assignment(np.eye(9),.01)
                shifted=[(D@x.reshape(17,9,9)@D.T).reshape(17,81) for x in blocks]
                variants[model]['equal_shots_with_1pct_assignment']=draw(shifted,scores,w,8192)
            out[label]=variants
    (DIR/'budget_sensitivity.json').write_text(json.dumps(out,indent=2)+'\n')
    for category,models in out.items():
        for model,costs in models.items():
            print(category,model,[(k,v['total_preparations'],round(v['rmse'],4))
                  for k,v in costs.items()],flush=True)


if __name__=='__main__':
    main()
