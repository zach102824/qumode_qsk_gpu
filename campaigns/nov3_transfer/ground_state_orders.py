"""Compare log-amplitude truncations against the exact even ground states."""
import csv
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

from field_star import OUT, walsh
from production import DEFAULT, cpu, load_ref, np

SIZES = (6,9,12,15,18,21,24)
ORDERS = (2,4,6)


def analyze(n):
    with np.load(OUT/f'learned_cost_N{n}.npz') as saved:
        seeds = saved['seeds']
    labels = np.arange(1<<(n-1),dtype=np.uint32)
    counts = np.zeros(len(labels),dtype=np.uint8)
    for bit in range(n-1):
        counts += ((labels>>bit)&1).astype(np.uint8)
    # Even physical strings determine the last bit from the other bits.
    parity = counts%2
    counts += parity
    masks = {d:counts==d for d in ORDERS}
    upper = counts>6
    rows = []
    rejected = 0
    for i,seed in enumerate(seeds):
        g = load_ref(DEFAULT,n,int(seed))['gs_even']
        g = g*np.sign(g.sum())
        if g.min()<=0:
            rejected+=1
            continue
        np.testing.assert_allclose(g@g,1,atol=1e-8,rtol=0)
        coeff = np.log(g)
        cpu.walsh_inplace_c(coeff,n-1)
        if n==12 and i==0:
            full = walsh(np.log(np.r_[g,g[::-1]]))/np.sqrt(2**(n+1))
            even = labels+(parity.astype(np.uint32)<<(n-1))
            np.testing.assert_allclose(coeff,full[even],atol=1e-10,rtol=0)
        coeff[0] = 0.
        denom = coeff@coeff
        sectors = [coeff[masks[d]] for d in ORDERS]+[coeff[upper]]
        shares = [float((part@part)/denom) for part in sectors]
        fidelities = []
        for d in ORDERS:
            partial = np.where(counts<=d,coeff,0.)
            cpu.walsh_inplace_c(partial,n-1)
            partial -= partial.max()
            np.exp(partial,out=partial)
            f = (g@partial)**2/(partial@partial)
            fidelities.append(float(f))
        assert all(0<=f<=1+1e-8 for f in fidelities)
        rows.append([n,int(seed),*shares,*fidelities])
    print('Analyzed',n,len(rows),'excluded for nonpositive amplitudes',rejected,flush=True)
    return rows,rejected


def main():
    with ProcessPoolExecutor(4,mp_context=get_context('spawn')) as pool:
        results = list(pool.map(analyze,SIZES))
    rows = [row for batch,_ in results for row in batch]
    with (OUT/'ground_state_orders_cases.csv').open('w',newline='') as stream:
        w = csv.writer(stream)
        w.writerow(['N','seed','pair_share','four_share','six_share','above_six_share',
                    'F_through_2','F_through_4','F_through_6'])
        w.writerows(rows)
    with (OUT/'ground_state_orders_summary.csv').open('w',newline='') as stream:
        w = csv.writer(stream)
        w.writerow(['N','cases','excluded','pair_share_pct','four_share_pct','six_share_pct',
                    'above_six_share_pct','F_through_2_pct','F_through_4_pct','F_through_6_pct',
                    'six_gain_median_pp','six_gain_p95_pp','six_gain_max_pp'])
        for n,(batch,rejected) in zip(SIZES,results):
            values = 100*np.asarray(batch)[:,2:]
            gain = values[:,-1]-values[:,-2]
            w.writerow([n,len(batch),rejected,*values.mean(0),*np.quantile(gain,[.5,.95,1])])


if __name__=='__main__':
    main()
