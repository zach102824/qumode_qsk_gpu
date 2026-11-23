"""Check whether L=7 finds a better basin when started from the L=8 QAOA profile."""
from extend_depth import DEST, QAOA, read
from production import DEFAULT, load_ref, np, runtime, worker_init, write_json
from production_reference import ReferenceSolver
from qaoa_matched import EvenQAOA, angles, features, optimize, small_training


def main():
    config = read(QAOA / 'config.json')
    old = read(DEST / 'transfer.json')
    x8 = np.array(old['8']['x'])
    loss = small_training(read(DEFAULT / 'manifest.json'), config)
    starts = [np.r_[np.delete(x8[:16].reshape(8, 2), layer, axis=0).ravel(),
                    x8[16], np.delete(x8[17:25], layer), x8[-1]] for layer in range(8)]
    fits = [optimize(lambda x: loss(x, 7), x, 400, 1e-7) for x in starts]
    best_index = max(range(len(fits)), key=lambda i: fits[i]['training_F'])
    new = fits[best_index]
    print('Training F', old['7']['training_F'], new['training_F'], old['8']['training_F'], flush=True)

    worker_init(0)
    results = {}
    for n in (24, 21, 6):
        solver = ReferenceSolver(n)
        qaoa = EvenQAOA(n, solver.xp)
        rows = []
        for path in sorted((DEST / 'cases' / f'N{n}').glob('*.json')):
            seed = int(path.stem)
            ref = load_ref(DEFAULT, n, seed)
            b = float(ref['B'])
            diag = solver.diagonal_for(ref['J'])
            gs = solver.xp.asarray(ref['gs_even'])
            cov = features(ref['J'], b, config)
            theta = angles(np.array(new['x']), 7, *cov, config['center'])[0]
            score, energy = qaoa.evaluate(theta[None], diag, gs, False, transverse_field=b)
            prior = read(path)
            rows.append([seed, prior['7']['transfer'][1], float(score[0]), prior['8']['transfer'][1],
                         prior['7']['transfer'][3] / n,
                         (float(energy[0]) - float(ref['E0'])) / n,
                         prior['8']['transfer'][3] / n])
        results[str(n)] = rows
        print(n, np.array(rows).mean(0)[1:], flush=True)
        runtime.free_memory_pool()
    write_json(DEST / 'qaoa_L7_schedule_diagnostic.json',
               {'dropped_layer': best_index + 1, 'fits': fits,
                'columns': ['seed', 'F_original_L7', 'F_warm_L7', 'F_original_L8',
                            'error_original_L7', 'error_warm_L7', 'error_original_L8'],
                'cases': results})


if __name__ == '__main__':
    main()
