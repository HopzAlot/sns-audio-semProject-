function f = extract_features(x, cfg)
% ZCR, RMS, energy, MFCCs and the 1x45 summary f.vec.
x   = x(:).';
win = hamming(cfg.winLen, 'periodic').';
nT  = 1 + floor((cfg.clipLen - cfg.winLen) / cfg.hopLen);

f.zcr = zeros(1, nT); f.rms = zeros(1, nT); f.energy = zeros(1, nT);
for t = 1:nT
    s = x((t-1)*cfg.hopLen + (1:cfg.winLen)) .* win;
    f.zcr(t)    = sum(s .* circshift(s, [0 1]) < 0);
    f.rms(t)    = sqrt(mean(s.^2));
    f.energy(t) = sum(s.^2);
end
[f.mfcc, f.deltaMfcc] = mfcc_extract(x, cfg.fs, cfg);

f.vec = [mean(f.zcr), std(f.zcr, 1), mean(f.rms), std(f.rms, 1), ...
         mean(f.energy), std(f.energy, 1), ...
         mean(f.mfcc, 2).', std(f.mfcc, 1, 2).', mean(f.deltaMfcc, 2).'];
end
