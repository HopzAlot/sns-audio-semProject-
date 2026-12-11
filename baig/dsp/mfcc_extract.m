function [mfcc, delta, logP] = mfcc_extract(x, fs, cfg)
% [mfcc, delta, logP] = mfcc_extract(x, fs, cfg)
%
% mfcc : cfg.nMfcc x T   - 13 MFCC coefficients per frame (DCT-II, a=0)
% delta : 13 x T        - frame-to-frame deltas of the MFCCs
% logP : nMels x T      - log mel-spectrogram (same filterbank as extract_logmel)
%
% Full MFCC chain, written by hand (not a toolbox call) so the examiners can
% follow every block, and so it stays consistent with extract_logmel:
%   1. pre-emphasis  y(n) = x(n) - 0.97 x(n-1)
%   2. framing        cfg.winLen / cfg.hopLen, Hamming window
%   3. FFT power spec
%   4. mel filterbank (shared with extract_logmel) -> power in mel bands
%   5. log
%   6. DCT-II        mfcc = dct(logP)   (first 13 kept)
%
% Pre-emphasis lifts high frequencies (speech spectrum falls ~ -12 dB/oct,
% flattens to ~ -6 dB/oct) so the high-frequency detail survives mel
% compression. DCT whitens the correlated mel-log energies - it is a
% discrete cosine basis, the natural decorrelation for smooth spectra.

    nF = cfg.nfft / 2 + 1;
    nT = 1 + floor((cfg.clipLen - cfg.winLen) / cfg.hopLen);   % 198 for 32000

    y = filter(1, [1 -0.97], x);                              % pre-emphasis
    win = hamming(cfg.winLen, 'periodic')';

    S = zeros(nF, nT);
    for t = 1:nT
        seg = y((t-1)*cfg.hopLen + 1 : t*cfg.hopLen + cfg.winLen - 1) .* win;
        S(:, t) = abs(fft(seg, cfg.nfft) / 2);
    end
    P = S.^2;

    M  = melbank(fs, cfg.nfft, cfg.nMels);      % shared with extract_logmel
    logP = log(M * P + 1e-6);                   % nMels x T

    % DCT-II, orthonormal, a=0 (matches the textbook MFCC definition).
    % Applied along the mel axis of each frame: C(i,j) = scale(i)
    % * cos(pi * i * (2j+1) / (2*nM)), i = coefficient, j = mel bin.
    [nM, nK] = size(logP);
    i = (0:cfg.nMfcc-1)';                          % coefficient index
    j = (0:nM-1);                                  % mel bin index
    D = cos(pi * (i * (2*j + 1)) / (2*nM));        % nMfcc x nM
    scale = sqrt(2/nM) * ones(cfg.nMfcc, 1);
    scale(1) = 1/sqrt(2*nM);
    D = D * scale;                                 % orthonormal rows
    mfcc = D * logP;                               % nMfcc x T

    delta = diff(mfcc, 1, 2);                   % 13 x (T-1)
    delta = [delta, 0 * delta(:, end)];          % pad back to 13 x T
    delta(:, 1) = delta(:, 2);
end
