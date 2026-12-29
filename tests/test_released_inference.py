import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch


class ReleasedInferenceTest(unittest.TestCase):
    def test_replay_uses_relative_metadata_and_preserves_raw_ranks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'manifests').mkdir()
            (root / 'predictions').mkdir()
            targets = [{'path': f'gallery/{label}.jpg', 'label': label} for label in range(2)]
            queries = [{'path': f'query/{label}.jpg', 'label': label} for label in range(2)]
            manifest = {'targets': targets, 'queries': queries, 'gallery_indices': [0, 1]}
            (root / 'manifests/cub.json').write_text(json.dumps(manifest))
            (root / 'inference.json').write_text(json.dumps({'datasets': {'cub': {'beam_size': 8}}}))
            codes = torch.tensor([[0] * 4, [1] * 4])
            torch.save({
                'format_version': 1, 'artifact_id': 'paired', 'kind': 'mambagir_fixed_identifiers',
                'target_paths': [row['path'] for row in targets], 'target_labels': [0, 1],
                'gallery_indices': [0, 1], 'target_codes': codes,
            }, root / 'cub_identifiers.pt')
            keys = torch.tensor([[[2] * 4, [0] * 4] + [[2] * 4] * 6,
                                 [[0] * 4, [1] * 4] + [[2] * 4] * 6])
            torch.save({'keys': keys}, root / 'predictions/cub.pt')
            process = subprocess.run(
                [sys.executable, '-m', 'mambagir.infer', 'cub', '--artifacts', str(root),
                 '--replay', '--output-dir', str(root / 'result')],
                capture_output=True, text=True,
            )
            self.assertEqual(process.returncode, 0, process.stderr)
            metrics = json.loads((root / 'result/metrics.json').read_text())
            self.assertEqual(metrics['recall'], {'1': 0.5, '4': 1.0, '8': 1.0})
            self.assertEqual(metrics['raw_key_hit'], {'1': 0, '4': 1, '8': 1})
            self.assertEqual(list(metrics['within_bucket_oracle']['recall']), ['1', '4', '8'])
            self.assertEqual(json.loads(process.stdout), metrics)

    def test_replay_from_output_file_counts_images_at_exact_cutoffs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'manifests').mkdir()
            targets = [{'path': f'g{i}.jpg', 'label': i} for i in range(8)]
            queries = [{'path': f'q{i}.jpg', 'label': i} for i in (0, 3, 7, 5)]
            manifest = {'targets': targets, 'queries': queries, 'gallery_indices': list(range(8))}
            (root / 'manifests/cub.json').write_text(json.dumps(manifest))
            (root / 'inference.json').write_text(json.dumps(
                {'datasets': {'cub': {'beam_size': 8, 'seed': 42}}}))
            codes = torch.arange(8).reshape(8, 1)
            torch.save({
                'format_version': 1, 'artifact_id': 'paired', 'kind': 'mambagir_fixed_identifiers',
                'target_paths': [row['path'] for row in targets], 'target_labels': list(range(8)),
                'gallery_indices': list(range(8)), 'target_codes': codes,
            }, root / 'cub_identifiers.pt')
            # The last query has no valid keys and must stay in the denominator.
            keys = codes.repeat(4, 1, 1)
            keys[-1].fill_(9)
            path = root / 'predictions.pt'
            torch.save({'keys': keys, 'tokenizer_id': 'paired'}, path)
            cmd = [sys.executable, '-m', 'mambagir.infer', 'cub', '--artifacts', str(root),
                   '--replay', str(path)]
            run = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            metrics = json.loads(run.stdout)
            self.assertEqual(metrics['recall'], {'1': .25, '4': .5, '8': .75})
            self.assertEqual(metrics['seed'], 42)
            torch.save({'keys': keys, 'tokenizer_id': 'different'}, path)
            run = subprocess.run(cmd, capture_output=True, text=True)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn('tokenizer', run.stderr)


if __name__ == '__main__':
    unittest.main()
