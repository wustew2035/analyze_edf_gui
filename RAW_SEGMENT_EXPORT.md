# Raw segment export

Use **Export raw segments (FIF)...** below section 4. Section 1 supplies channels; section 2 controls baseline, stimulation, or both. Sections 3/4 supply relative windows or annotation pairs. Choose a parent folder; each export creates a unique `raw_segments_*` directory.

Each segment is saved separately as `segment_NNN_raw.fif`, using double-precision MNE FIF. No GUI bandpass, notch, RMS, rectification or resampling is applied. These are MNE-decoded EDF samples, not original EDF digital counts. Existing EDF acquisition filters cannot be undone. Channel metadata, measurement timing and cropped annotations are retained by MNE.

Windows are half-open `[start, stop)` relative to recording start; off-grid boundaries include only sample timestamps inside the interval. Out-of-recording, nonfinite, reversed and empty windows are rejected without clipping. Source data is not modified; overlapping selections remain separate files. Incomplete batches are removed if a write fails.

`manifest.json` records source EDF path, selected channels, sampling rate, event labels, anchor/window times, actual first/last sample times and zero-based source sample indices (exclusive stop). FIF retains MNE first_samp / measurement-time semantics. `segment.times` starts at zero; use the manifest for source-relative timestamps.

```python
import mne
raw = mne.io.read_raw_fif('raw_segments_.../segment_001_raw.fif', preload=True)
data = raw.get_data()  # channels x samples; voltage channels in volts
```

## Validation

From project workspace:

```sh
.venv-mne/bin/python -m unittest discover -s github_analyze_edf_gui -p test_raw_export.py -v
python -m py_compile github_analyze_edf_gui/analyze_edf_gui.py
git -C github_analyze_edf_gui diff --check
```

Validated using MNE 1.12.1: exact sample round-trip; channel selection; annotations; source immutability; nonzero first_samp; end-of-recording and off-grid windows; unique export directories; invalid windows; cleanup on simulated disk failure. Three test methods passed. Interactive desktop button behavior and a real EDF round-trip have not been tested in this headless session.
