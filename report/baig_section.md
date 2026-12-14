# Section: Literature Review, Dataset Collection, Preprocessing, and Feature Extraction
**Author:** Baig (NUST CEME, Signals and Systems Lab, Fall 2026)

---

## 1. Literature Review & Theoretical Background

Audio classification — discriminating between **speech, music, and noise** — sits at the intersection of digital signal processing, acoustic phonetics, and pattern recognition. 

### 1.1 Acoustic Characteristics of the Three Classes
- **Speech:** Characterized by quasi-periodic vocal-fold vibration (voiced sounds) mixed with stochastic turbulent noise (unvoiced fricatives). Fundamental frequency ($f_0$) typically ranges from 85 Hz to 255 Hz. The spectral envelope is shaped by the vocal-tract resonators (formants), with prominent energy below 4 kHz.
- **Music:** Exhibiting structured harmonic relationships (notes, chords, polyphony) with steady pitch contours, sustained tonal centers, and dynamic rhythms. Frequency content spans a much wider bandwidth (up to 16 kHz and beyond) and includes percussive transients.
- **Noise:** Stochastic, unstructured acoustic events (environmental sounds, wind, traffic, machinery) lacking stable pitch or harmonic structure. Often exhibits high zero-crossing rates and flat or unstructured spectral profiles.

### 1.2 The Source-Filter Model of Speech Production
Human speech is modelled as an excitation source (periodic glottal pulses for voiced sounds, noise turbulence for unvoiced) filtered by the time-varying vocal tract (pharynx, oral cavity, nasal cavity). Mathematically, the acoustic speech signal $s(n)$ is the convolution of the excitation $e(n)$ with the vocal-tract impulse response $h(n)$ and lip radiation $r(n)$:
$$s(n) = e(n) * h(n) * r(n)$$
Digital feature extraction aims to deconvolve this mixture, separating the excitation (pitch) from the spectral envelope (formants/timbre).

### 1.3 Time-Frequency Analysis, Mel Scale, and MFCCs
The Short-Time Fourier Transform (STFT) provides a time-resolved frequency representation:
$$X(m, \omega) = \sum_{n=-\infty}^{\infty} x(n) w(n - mH) e^{-j\omega n}$$
where $w(n)$ is a Hamming analysis window (length 25 ms, hop 10 ms) and $H$ is the hop size (160 samples at 16 kHz). 

Because human pitch and frequency resolution are logarithmic at higher frequencies, linear FFT bins are perceptually warped onto the **Mel scale**:
$$m = 2595 \log_{10}\left(1 + \frac{f}{700}\right)$$
Triangular filterbanks spaced uniformly along the Mel scale integrate spectral power into $M=64$ bands. Taking the logarithm ($\log(S + \epsilon)$) compresses dynamic range and mimics human loudness perception. 

**Mel-Frequency Cepstral Coefficients (MFCCs)** are obtained by applying the Discrete Cosine Transform (DCT-II) to the log-mel spectrum:
$$c_i = \sqrt{\frac{2}{M}} \sum_{j=1}^{M} \log(S_j) \cos\left(\frac{\pi i (2j - 1)}{2M}\right)$$
The DCT decorrelates the filterbank energies and concentrates signal variance into the first few coefficients (we keep 13), capturing the smooth spectral envelope (formants) while discarding fine harmonic ripple. Delta coefficients ($\Delta c_i$) capture temporal dynamics (speech transitions and rhythm).

---

## 2. Dataset Collection and Management

### 2.1 Sources
- **Noise:** UrbanSound8K urban environmental noise classes (air conditioner, car horn, drilling, engine idling, jackhammer, siren, gun shot, dog bark). *Note: `street_music` and `children_playing` were deliberately excluded* to prevent class contamination.
- **Music:** GTZAN Music collection (30 s recordings across 10 genres).
- **Speech:** LibriSpeech (clean read American English).

All sources are distributed via public HuggingFace mirrors; source recordings are stored unaltered (16 kHz mono) in the shared OneDrive `data/raw/` folder, and are cut into non-overlapping 2 s clips locally.

### 2.2 Recording-Level Splitting (Avoiding Data Leakage)
A critical flaw in audio classification is splitting clips from the *same* long recording across train and test sets (causing the model to memorise speaker/background acoustic signatures rather than generalising). In our pipeline, **recordings are assigned whole** to splits in a strict **70% train / 15% validation / 15% test** ratio.

The resulting dataset (2,987 clips of 2.0 s @ 16 kHz, 32,000 samples each, from 837 source recordings):

| Split | Speech | Music | Noise | Total |
|---|---|---|---|---|
| train | 1,001 | 733 | 368 | 2,102 |
| val   | 208   | 150 | 72  | 430   |
| test  | 219   | 165 | 71  | 455   |

The noise class is the smallest: the UrbanSound8K noise subset available via the public mirror contains only ~344 valid clips after excluding `street_music`/`children_playing`, an inherent source limitation. Augmentation doubles the training examples of every class but does not balance them, so the training loss weights each class by the inverse of its count.

---

## 3. Preprocessing Chain

Every raw audio recording passes through a deterministic Python preprocessing function (`preprocess` in `sns_baig.py`) before feature extraction:
1. **Monaural Conversion:** Stereo channels are averaged to form a single mono stream: $x_{\text{mono}}(n) = \frac{x_L(n) + x_R(n)}{2}$.
2. **Resampling:** Resampled to exactly **16 kHz** using an anti-aliasing polyphase FIR filter (Nyquist frequency 8 kHz).
3. **Band-pass Filtering:** A **4th-order Butterworth band-pass filter (50 Hz – 7.5 kHz)** implemented with zero-phase forward-backward filtering (`filtfilt`). The 50 Hz lower cutoff removes AC hum, DC offset, and wind rumble; the 7.5 kHz upper cutoff removes inaudible ultrasonic artifacts while preserving speech and music detail below the 8 kHz Nyquist limit.
4. **Peak Normalization:** Rescaled such that $\max|x(n)| = 0.95$, ensuring consistent signal amplitude across diverse source volumes.
5. **Padding / Trimming:** Zero-padded (centered) or trimmed to an exact length of **$2.0\text{ s} = 32,000\text{ samples}$**.

---

## 4. Feature Extraction & Augmentation

### 4.1 Handcrafted Summary Vector ($F \in \mathbb{R}^{45}$)
For baseline analysis and comparison, each clip is summarized into a 45-dimensional feature vector:
- **ZCR (Zero-Crossing Rate):** Mean and standard deviation over frames (high for noise and unvoiced fricatives, low for voiced vowels).
- **RMS and Energy:** Mean and standard deviation of energy per frame.
- **MFCC Statistics:** Mean and standard deviation of the 13 MFCC coefficients (26 features) + mean of the 13 delta-MFCCs (13 features). Total: $6 + 26 + 13 = 45$ features.

### 4.2 Log-Mel Spectrograms ($X \in \mathbb{R}^{64 \times 198 \times 1 \times N}$)
The primary input to the classifier is the 64-band log-mel spectrogram computed with a 25 ms Hamming window (400 samples) and 10 ms hop (160 samples), yielding 198 time frames. Saved as single-precision matrices in `-v7` `.mat` files without language-specific objects, ensuring seamless cross-language loading via `scipy.io.loadmat`.

### 4.3 Data Augmentation (Training Split Only)
To prevent overfitting, the training split is augmented with 1 copy per clip using randomized transformations:
1. **Gain:** Random scaling $\pm 6\text{ dB}$.
2. **Time Shift:** Circular shift up to $\pm 0.5\text{ s}$.
3. **Additive Noise:** White noise at $20\text{--}30\text{ dB}$ SNR.
4. **Pitch Shifting:** $\pm 2$ semitones (speech and music classes only).
5. **Time Stretching:** Rate scaling between $0.9\times$ and $1.1\times$.

---

## 5. Figures

![Magnitude and phase of the band-pass filter. The signal is filtered forwards and backwards, so the applied phase is zero and the magnitude is squared](../results/baig/filters_bp.png)

![Magnitude and phase of the low-pass filter](../results/baig/filters_lp.png)

![Magnitude and phase of the high-pass filter](../results/baig/filters_hp.png)

![A speech clip with added 25 Hz rumble and a 7.8 kHz tone, before and after band-pass filtering](../results/baig/before_after_spec.png)

![One test clip of each class: waveform, log-mel spectrogram and MFCCs](../results/baig/examples_per_class.png)

![Clip-level features by class, validation and test clips. In this dataset speech has the highest mean zero-crossing rate and the lowest RMS](../results/baig/features_boxplots.png)
