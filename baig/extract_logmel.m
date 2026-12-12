function S = extract_logmel(x, cfg)
% 64x198 single log-mel spectrogram of a preprocessed 2 s clip.
x   = x(:).';
win = hamming(cfg.winLen, 'periodic').';
nT  = 1 + floor((cfg.clipLen - cfg.winLen) / cfg.hopLen);
nF  = cfg.nfft/2 + 1;

P = zeros(nF, nT);
for t = 1:nT
    seg = x((t-1)*cfg.hopLen + (1:cfg.winLen)) .* win;
    Y = fft(seg, cfg.nfft);
    P(:, t) = abs(Y(1:nF).' / 2).^2;
end
S = single(log(melbank(cfg.fs, cfg.nfft, cfg.nMels) * P + 1e-6));
end
