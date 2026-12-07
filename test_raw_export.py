"""Headless export regression tests: python -m unittest test_raw_export.py."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mne
import numpy as np
from analyze_edf_gui import export_raw_segments, EDFAnalysisSetupGUI


class RawExportTests(unittest.TestCase):
    def test_roundtrip(self):
        for first_samp in (0, 200):
            with self.subTest(first_samp=first_samp), tempfile.TemporaryDirectory() as folder:
                values = np.arange(600, dtype=float).reshape(2, 300) * 1e-7
                raw = mne.io.RawArray(values, mne.create_info(['A', 'B'], 100, ['eeg', 'emg']),
                                      first_samp=first_samp, verbose='ERROR')
                raw.set_annotations(mne.Annotations([0.5, 1.2, 2.8], [0, 0.1, 0], ['start', 'inside', 'outside']))
                original_annotations = raw.annotations.copy()
                events = [('baseline', 1., (-0.5, 0.5)), ('comparison', 2., (0., 1.))]
                out = export_raw_segments(raw, ['B'], events, 'source.edf', folder, 'baseline_and_stimulation')
                manifest = json.loads((out / 'manifest.json').read_text())
                for entry, (start, stop) in zip(manifest['segments'], [(50, 150), (200, 300)]):
                    restored = mne.io.read_raw_fif(str(out / entry['file']), preload=True, verbose='ERROR')
                    self.assertEqual(restored.ch_names, ['B'])
                    self.assertEqual(restored.first_samp, first_samp + start)
                    np.testing.assert_array_equal(restored.get_data(), values[1:2, start:stop])
                    self.assertEqual(entry['source_stop_sample_exclusive'], stop)
                restored = mne.io.read_raw_fif(str(out / 'segment_001_raw.fif'), verbose='ERROR')
                self.assertIn('inside', restored.annotations.description)
                self.assertNotIn('outside', restored.annotations.description)
                np.testing.assert_array_equal(raw.get_data(), values)
                np.testing.assert_array_equal(raw.annotations.onset, original_annotations.onset)
                # Second export must not overwrite the first batch.
                out2 = export_raw_segments(raw, ['A'], events, 'source.edf', folder, 'baseline_and_stimulation')
                self.assertNotEqual(out, out2)

    def test_invalid_windows_and_cleanup(self):
        raw = mne.io.RawArray(np.zeros((1, 100)), mne.create_info(['A'], 100), verbose='ERROR')
        with tempfile.TemporaryDirectory() as folder:
            for window in [(-1, 0.5), (0, 2), (float('nan'), 1), (0.001, 0.002)]:
                with self.assertRaises(ValueError):
                    export_raw_segments(raw, ['A'], [('bad', 0, window)], 'x.edf', folder, 'baseline')
                self.assertEqual(list(Path(folder).iterdir()), [])
            with patch.object(mne.io.BaseRaw, 'save', side_effect=OSError('disk failure')):
                with self.assertRaises(OSError):
                    export_raw_segments(raw, ['A'], [('ok', 0, (0, 1))], 'x.edf', folder, 'baseline')
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_off_grid_half_open_window(self):
        raw = mne.io.RawArray(np.arange(100).reshape(1, -1).astype(float),
                              mne.create_info(['A'], 100), verbose='ERROR')
        with tempfile.TemporaryDirectory() as folder:
            out = export_raw_segments(raw, ['A'], [('off grid', 0, (0.011, 0.041))], 'x', folder, 'baseline')
            restored = mne.io.read_raw_fif(str(out / 'segment_001_raw.fif'), preload=True, verbose='ERROR')
            np.testing.assert_array_equal(restored.get_data(), [[2., 3., 4.]])


if __name__ == '__main__':
    unittest.main()
