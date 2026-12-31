# Persian Speech Recognition and Keyword Spotting with MFCC + DTW

Our final project for the Natural Language Processing course at the University of Kashan.
Sina Mozaffari Rad (40021160214), with team members 40021160014 and 40021160009.

We built a small speech recognizer for Persian without any neural network. We recorded the audio ourselves,
cleaned it, extracted MFCC features, and compared recordings with Dynamic Time Warping (DTW). We used this for
two tasks:

1. **Recognising single words.** Six Persian words:
   سلام *salām* · خداحافظ *khodāhāfez* · بله *bale* · خیر *kheyr* · متشکرم *motashakkeram* · بسیار عالی *besyār āli*
2. **Keyword spotting.** Finding where these words occur inside full sentences, spoken by three different
   speakers, with a start and end time for each one.

<p align="center"><img src="docs/figures/pipeline.png" width="100%" alt="System pipeline"></p>

## Results

| Task | Setup | Result |
|------|-------|--------|
| Single words | 6 words × 5 recordings: 3 for the templates, 2 for testing | **100 % accuracy** (12 / 12) |
| Keyword spotting | ~0.12 h of labelled sentences, 140 keyword occurrences | **F1 0.78**: precision 82.5 %, recall 74.3 % (confidence threshold 0.79) |
| Different speaking speed | Audio stretched from 0.7× to 1.3× | F1 0.86 at normal speed, 0.57–0.75 at the other speeds |
| Background noise | Noise added at SNR from 25 dB down to 0 dB | F1 0.63 at 25 dB, 0.30 at 20 dB, and 0 below that |

The 100 % on single words looks good, but the test set is only 12 recordings. The keyword-spotting numbers, with three speakers, are the more honest measure. Noise is clearly the
weak point: plain MFCC with template matching breaks down quickly once there is real noise.

<p align="center">
  <img src="docs/figures/confusion_matrix.png" width="45%" alt="Confusion matrix">
  <img src="docs/figures/pr_curve.png" width="45%" alt="Precision-recall curve">
</p>

## 1. Recording and cleaning: `AudioRecorder`

- 16 kHz mono recording with `sounddevice`, saved as WAV.
- Silence at the start and end is cut (`librosa.effects.trim`, 25 dB), the volume is normalised, and a 4th-order
  Butterworth **300–3400 Hz band-pass** filter keeps only the speech band.
- For each word we plotted the waveform, the spectrum and energy statistics, to check that the recordings were
  usable.

<p align="center"><img src="docs/figures/waveform.png" width="70%" alt="Waveform"></p>

## 2. Features: `FeatureExtractor`

- 13 MFCCs plus their first and second derivatives (delta and delta-delta), so 39 values per frame,
  normalised to zero mean and unit variance for each recording.
- To choose `n_mfcc`, `n_fft`, `hop_length` and `n_mels`, we ran a grid search and scored each setting by
  between-class scatter divided by within-class scatter (BSS/WSS). A higher value means the six words are
  further apart in feature space.

<p align="center">
  <img src="docs/figures/mfcc_per_word.png" width="55%" alt="MFCC per word">
  <img src="docs/figures/mfcc_grid_search.png" width="38%" alt="MFCC grid search">
</p>

## 3. DTW: `DTWAlgorithm`

- DTW written from scratch, with a **Sakoe–Chiba** band so the warping path cannot go too far from the
  diagonal. We checked it against the `dtw` library.
- We compared four distance measures (Euclidean, Manhattan, cosine, correlation) on every pair of words.
  Cosine was the best choice for us: it separated the words well and took about 4 ms per comparison, while
  correlation took about 1.4 s. All results are in
  [`results/DTWAlgorithm/dtw_comparison_results.csv`](results/DTWAlgorithm/dtw_comparison_results.csv).

<p align="center">
  <img src="docs/figures/dtw_alignment.png" width="55%" alt="DTW alignment">
  <img src="docs/figures/metric_tradeoff.png" width="38%" alt="Metric trade-off">
</p>

## 4. Single-word recogniser: `DTWBasedASR`

For each word we aligned the best recordings with DTW and averaged them into one template. A new recording is
given the label of the closest template. The DTW distance is turned into a confidence value, and if the
confidence is under a threshold the word is rejected as unknown.

## 5. Keyword spotting: `KeywordSpotter`

- **Data:** sentences recorded by the three of us. We labelled the start and end time of every keyword with a
  small tool we wrote (`AudioAnnotator`) and saved the labels as JSON (see [`annotations/`](annotations)).
- **Subsequence DTW:** each keyword template slides over the MFCCs of the sentence, and every window with a low
  enough cost becomes a candidate. `OptimizedSubsequenceDTW` is a faster version with vectorised cost matrices.
- **Several templates per keyword**, because the same word sounds different from different speakers. We also
  tried a garbage (filler) model for rejecting non-keyword speech, in
  [`keyword_spotting_garbage_model.ipynb`](keyword_spotting_garbage_model.ipynb).
- **Post-processing:** if two detections overlap by more than 50 %, only the stronger one is kept.
- **Evaluation** (`KeywordSpottingEvaluator`): precision, recall, F1, miss rate and false alarms per hour for
  a range of thresholds, DET and precision–recall curves, and the noise and speed tests.
- **GUI** (`KeywordSpotterGUI`, Tkinter): record or open a file and see the detected keywords on the waveform.
  Persian text is shown right-to-left with `arabic_reshaper` and `python-bidi`.

<p align="center">
  <img src="docs/figures/det_curve.png" width="32%" alt="DET curve">
  <img src="docs/figures/noise_robustness.png" width="32%" alt="Noise robustness">
  <img src="docs/figures/speech_rate.png" width="32%" alt="Speech-rate robustness">
</p>

## What we would do differently

- Record more speakers, and test single words on a larger set and on speakers that are not in the templates.
- Make the features more robust to noise, for example with spectral subtraction or by adding noisy copies of
  the templates.
- The false-alarm rate (about 190 per hour at the best F1) is too high for real use. A proper garbage model or
  a second check on each detection would be needed.

## Files

```
Persian_ASR_DTW.ipynb                  Main notebook: all five parts, with outputs
keyword_spotting_garbage_model.ipynb   Keyword spotting with a garbage (filler) model
models/
  dtw_asr_model.pkl                    Trained single-word templates
  KeywordSpotter_complete1.pkl         Trained keyword-spotting templates
data/
  raw_recordings/, clean_recordings/   6 words × 5 recordings (raw and cleaned)
  noise/babble_noise.wav               Noise used in the robustness test
training_data/
  Phase1/                              Single-word recordings (one speaker, and three speakers)
  Phase2/                              Sentences + keyword labels, per speaker and batch
tests/
  TEST/, mini_TEST/                    Test sentences (.wav + transcript + keyword labels)
annotations/                           Copy of all keyword labels (JSON)
results/                               Signal statistics, MFCC analysis, DTW metric comparison
docs/
  Project_Report.pdf                   Full report (in Persian)
  figures/                             Figures in this README (+ make_pipeline.py)
```

All audio is 16 kHz mono WAV, recorded by the three of us. The notebook runs end to end from the repository
root.

## Requirements

```bash
pip install numpy scipy librosa soundfile sounddevice matplotlib seaborn pandas scikit-learn dtw-python arabic-reshaper python-bidi pygame
```
