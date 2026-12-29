import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from mambagir.__main__ import main
from mambagir.runtime import summarize_reports


class CliTests(unittest.TestCase):
    def test_four_dataset_average_is_unweighted_and_can_be_summarized(self):
        from mambagir.runtime import average_datasets
        reports = {}
        for i, name in enumerate(('cub', 'cars', 'aircraft', 'inshop')):
            reports[name] = {'seed': 4, 'num_queries': 10 if i < 3 else 10000,
                             'num_gallery': 100, 'beam_size': 8, 'identifier_length': 4,
                             'recall': {'1': 0. if i < 3 else 1.}}
        reports['cub']['recall'].update({'4': 0.5, '8': 1.0})
        result = average_datasets(reports)
        self.assertEqual(result['recall'], {'1': .25})
        self.assertEqual(result['datasets']['cub'], {'1': 0.})
        reports['cub']['seed'] = 5
        with self.assertRaises(ValueError):
            average_datasets(reports)

    def test_cli_help_is_available_without_loading_pretrained_models(self):
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream), self.assertRaises(SystemExit) as result:
            main(['--help'])
        self.assertEqual(result.exception.code, 0)
        self.assertIn('train-tokenizer', stream.getvalue())

    def test_aggregate_each_image_cutoff_across_datasets_then_seeds(self):
        from mambagir.runtime import average_datasets
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for seed in (1, 2):
                reports = {
                    name: {'seed': seed, 'num_queries': 10 ** i, 'num_gallery': 100,
                           'beam_size': 8, 'identifier_length': 4,
                           'recall': {'1': 0., '4': .1 * (i + seed), '8': .8 + .1 * seed}}
                    for i, name in enumerate(('cub', 'cars', 'aircraft', 'inshop'))
                }
                mean = average_datasets(reports)
                self.assertAlmostEqual(mean['recall']['4'], .1 * (1.5 + seed))
                self.assertAlmostEqual(mean['datasets']['cub']['8'], .8 + .1 * seed)
                path = Path(directory) / f'{seed}.json'
                path.write_text(json.dumps(mean))
                paths.append(path)
            scores = summarize_reports(paths)['recall']
            self.assertAlmostEqual(scores['4']['mean'], .30)
            self.assertAlmostEqual(scores['8']['mean'], .95)
            self.assertAlmostEqual(scores['8']['std'], .1 / 2 ** .5)

    def test_independent_run_mean_and_sample_deviation(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for seed, score in enumerate([.8, .9, 1.]):
                path = Path(directory) / f'{seed}.json'
                recall = {'1': score, '4': 1.0, '8': 1.0} if seed == 0 else {'1': score}
                path.write_text(json.dumps({'seed': seed, 'num_queries': 10, 'num_gallery': 20,
                    'beam_size': 8, 'identifier_length': 4, 'recall': recall}))
                paths.append(path)
            report = summarize_reports(paths)
        self.assertEqual(set(report['recall']), {'1'})
        self.assertAlmostEqual(report['recall']['1']['mean'], .9)
        self.assertAlmostEqual(report['recall']['1']['std'], .1)


if __name__ == '__main__':
    unittest.main()
