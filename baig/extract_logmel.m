function S = extract_logmel(x, cfg)
% S = extract_logmel(x, cfg)
% 64 x 198 single log-mel spectrogram of a 32000-sample, 16 kHz clip.
% This is THE ONLY place in the project where spectrograms are computed
% (README sec 4.1), so it must be deterministic: same filterbank and
% same log offset everywhere it is called (training, test, channel test).
%
%   x   : 1 x 32000 double, fs = cfg.fs (already preprocessed)
%   cfg : sns_config()
%   S   : cfg.nMels x cfg.nFrames single
%
% Chain (hand-written, toolbox-free so it runs on any MATLAB and can be
% mirrored in Python for testing):
%   framing 25 ms Hamming, 10 ms hop -> 512-point FFT power spectrum
%   -> 64-band mel filterbank (melbank.m, shared with extract_features)
%   -> log(S + 1e-6)
%
% The suggested toolbox call in TASKS_Baig.md step 6 (melSpectrogram) is
% equivalent; we use the hand version for cross-machine reproducibility.

    nF = cfg.nfft / 2 + 1;
    win = hamming(cfg.winLen, 'periodic')';
    nT = 1 + floor((cfg.clipLen - cfg.winLen) / cfg.hopLen);   % 198

    P = zeros(nF, nT);
    for t = 1:nT
        seg = x((t-1)*cfg.hopLen + 1 : t*cfg.hopLen + cfg.winLen - 1) .* win;
        P(:, t) = abs(fft(seg, cfg.nfft) / 2).^2;
    end
    M = melbank(cfg.fs, cfg.nfft, cfg.nMels);
    S = single(log(M * P + 1e-6));
end
