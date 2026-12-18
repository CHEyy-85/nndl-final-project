"""Independent metric, alignment and comparison-contract checks."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.score_benchmarks import score_prediction, write_report


class ScoringTests(unittest.TestCase):
    def test_state_error_sums_coordinates_and_clusters_standard_error(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # x0 deliberately differs: the evaluator must score x[:,1:].
            x = np.zeros((2, 4, 2))
            x[:, 0] = 100
            x[0, 1:] = [1, 2]
            x[1, 1:] = [3, 4]
            np.savez(root/'main.npz', x=x, s=np.zeros((2, 3)))
            np.savez(root/'pred.npz', x_hat=np.zeros((2, 3, 2)))
            report = score_prediction(root/'main.npz', root/'pred.npz')
            row = report['rows'][0]
            self.assertEqual(row['mse'], 15.)
            self.assertAlmostEqual(row['mse_se'], 10.)

    def test_injection_axes_window_and_paired_delta(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            np.savez(root/'inject_test.npz', x=np.zeros((2, 16, 2)), s=np.zeros((2, 15)),
                     a_grid=[0., 2.], t_o=3)
            prediction = np.zeros((2, 2, 15, 2))
            prediction[1, :, 2] = [3., 4.]
            np.savez(root/'pred.npz', x_hat=prediction)
            rows = score_prediction(root/'inject_test.npz', root/'pred.npz')['rows']
            self.assertEqual(rows[0]['mse'], 0)
            self.assertAlmostEqual(rows[1]['mse'], 25/15)
            self.assertAlmostEqual(rows[1]['response_mse'], 25/11)
            self.assertEqual(rows[1]['injection_step_mse'], 25)
            self.assertEqual(rows[1]['delta_mse_vs_zero'], rows[1]['mse'])

    def test_reject_unverified_partial_misaligned_and_wrong_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            np.savez(root/'main.npz', x=np.zeros((2, 4, 2)), s=np.zeros((2, 3)))
            base = dict(x_hat=np.zeros((2, 3, 2)), analytic_exact=np.zeros(2, dtype=bool),
                        convergence_checked=np.ones(2, dtype=bool), convergence_passed=np.ones(2, dtype=bool))
            for update in [dict(partial_run=True), dict(source_sequence_indices=[1, 0]),
                           dict(source_sha256='wrong'), dict(convergence_passed=[False, True]),
                           dict(start_policy='known-a')]:
                np.savez(root/'pred.npz', **(base | update))
                with self.assertRaises(ValueError):
                    score_prediction(root/'main.npz', root/'pred.npz', require_checked=True)

    def test_transformer_table_populates_matching_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            row = dict(dataset='main_nu3.npz', sequences=2000, mse=.2, mse_se=.01, status='Checked quadrature')
            report = dict(dataset=row['dataset'], bayesian=dict(rows=[row]),
                          transformer=dict(rows=[dict(row, mse=.3, mse_se=.02)]))
            write_report([report], Path(directory))
            text = (Path(directory)/'benchmark_results.md').read_text()
            self.assertIn('0.300000 ± 0.020000', text)
            self.assertIn('0.100000', text)
            parsed = json.loads((Path(directory)/'benchmark_results.json').read_text())
            self.assertEqual(parsed['benchmarks'][0]['transformer']['rows'][0]['mse'], .3)


if __name__ == '__main__':
    unittest.main()
