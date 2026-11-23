"""Restart around the N=6 joint winner, then score the frozen winner."""
import sys
from concurrent.futures import ProcessPoolExecutor
import test_transfer_coefficients as pilot
from test_initialization import np, objectives, optimize, read, write_json

DEST = pilot.DEST.parent / 'transfer_restart_pilot'


def search(depth):
    joint = read(pilot.DEST / f'L{depth}.json')['joint']
    x = np.asarray(joint['x'])
    train, _ = objectives(depth)
    runs = []
    for i in range(16):
        rng = np.random.default_rng([231124, depth, i])
        trial = x.copy()
        idx = pilot.transfer_slice(depth)
        trial[idx] += rng.normal(0, (.25, .75, 1.5, 2.)[i % 4], depth + 2)
        if i >= 8:
            trial[1:1+3*depth] += rng.normal(0, .20, 3*depth)
        runs.append(optimize(train, trial))
    winner = max([joint, *runs], key=lambda r: r['train_F'])
    write_json(DEST / f'L{depth}.json', dict(joint=joint, restart=winner))
    write_json(DEST / f'starts_L{depth}.json', runs)
    print(depth, joint['train_F'], winner['train_F'], flush=True)


if __name__ == '__main__':
    DEST.mkdir(exist_ok=True)
    if sys.argv[1] == 'train':
        with ProcessPoolExecutor(2) as pool:
            list(pool.map(search, (6, 8)))
    else:
        pilot.DEST = DEST
        pilot.SIZES = (6, 12, 24)
        pilot.score({d:read(DEST / f'L{d}.json') for d in (6, 8)})
