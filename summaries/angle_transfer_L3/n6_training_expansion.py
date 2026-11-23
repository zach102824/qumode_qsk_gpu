"""Add 210 fresh six-spin samples and replay the existing twelve-spin validation."""
import json

from n6_field_transfer import OUT, compare, cpu, load, np, shifted_catalog, train


if __name__ == '__main__':
    original = [load(6, i) for i in range(70)]
    extra = [(cpu.Model(6, seed, 0.0), None, None) for seed in range(6900000, 6900210)]
    rng = np.random.default_rng(65124)
    original_fields = rng.permutation(np.linspace(.35, 1.35, len(original)))
    extra_fields = rng.permutation(np.linspace(.35, 1.35, len(extra)))
    catalog = shifted_catalog(original, original_fields) + shifted_catalog(extra, extra_fields)
    fit = train((6,), {6: catalog})
    (OUT / 'n6_training_expansion_fit.json').write_text(json.dumps(fit, indent=2) + '\n')
    fits = json.loads((OUT / 'n6_field_transfer_fits.json').read_text())
    fits['anchors'] = {float(k): v for k, v in fits['anchors'].items()}
    fits['wide280'] = fit
    compare(fits, OUT / 'n6_training_expansion_validation.csv')
