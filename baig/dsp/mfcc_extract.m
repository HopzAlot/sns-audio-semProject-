function [mfcc, delta, logP] = mfcc_extract(x, fs, cfg)
% 13 MFCCs, their deltas and the log-mel energies, per frame.
x   = x(:).';
y   = filter([1 -0.97], 1, x);      % pre-emphasis
win = hamming(cfg.winLen, 'periodic').';
nT  = 1 + floor((cfg.clipLen - cfg.winLen) / cfg.hopLen);
nF  = cfg.nfft/2 + 1;

P = zeros(nF, nT);
for t = 1:nT
    seg = y((t-1)*cfg.hopLen + (1:cfg.winLen)) .* win;
    Y = fft(seg, cfg.nfft);
    P(:, t) = abs(Y(1:nF).' / 2).^2;
end
logP = log(melbank(fs, cfg.nfft, cfg.nMels) * P + 1e-6);

% orthonormal DCT-II
i = (0:cfg.nMfcc-1).';
j = 0:cfg.nMels-1;
D = cos(pi * i * (2*j + 1) / (2*cfg.nMels)) * sqrt(2/cfg.nMels);
D(1, :) = D(1, :) / sqrt(2);
mfcc  = D * logP;
delta = gradient(mfcc);             % along time
end
