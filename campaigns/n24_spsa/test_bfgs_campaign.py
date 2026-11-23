import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import bfgs_campaign as campaign
from qumode_qsk_gpu.bfgs import select_by_energy
from qumode_qsk_gpu.starts import all_starts

class BfgsCampaignTests(unittest.TestCase):
    def test_energy_selection_ignores_larger_fidelity(self):
        rows = [dict(start_index=k, best_E=-2. if k == 7 else -1., F=.2 if k == 7 else .9) for k in range(16)]
        selected = select_by_energy(rows)
        self.assertEqual(selected['selected_start'], 7)
        self.assertEqual(selected['selected_F'], .2)
        self.assertTrue(selected['max_F_from_different_start'])

    def test_original_sixteen_independent_starts_both_circuits_all_depths(self):
        for method in ('nov3', 'qaoa'):
            for L in range(1, 7):
                starts = all_starts(831124000, L, method)
                self.assertEqual(len(starts), 16)
                self.assertEqual(len({s['x_sha256'] for s in starts}), 16)
                self.assertEqual(sum(s['width_class'] == 'narrow' for s in starts), 8)

    def test_failed_predecessor_never_launches_workers(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            source = out/'predecessor'
            source.mkdir()
            (source/'coordinator.json').write_text(json.dumps(dict(state='failed', returncodes=[1, 0])))
            with patch.object(campaign, 'check_manifest', return_value=dict(source=str(source))), patch.object(campaign.subprocess, 'Popen') as spawn:
                with self.assertRaises(AssertionError):
                    campaign.launch(out)
                spawn.assert_not_called()

if __name__ == '__main__':
    unittest.main()
