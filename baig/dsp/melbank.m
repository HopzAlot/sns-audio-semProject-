function M = melbank(fs, nfft, nMels, fMin, fMax)
% M = melbank(fs, nfft, nMels) returns an nMels x (nfft/2+1) matrix of
% triangular mel-frequency filters on the HTK mel scale.
%
%   fMin/fMax (optional) default to 0 and fs/2.
%
% Both extract_logmel and extract_features build their mel filterbank here,
% so the 13 MFCCs and the 64-band log-mel spectrogram use the SAME filterbank
% (README sec 4.1). This is deliberately toolbox-free so it behaves identically
% across machines.
%
Viva note: mel scale compresses low frequencies (human ear resolution is
% roughly linear in mel) and expands high ones. Triangular filters sum
% log-power over each mel band; the result approximates a coarse
% short-time Fourier transform with perceptually spaced bins.

    if nargin < 4 || isempty(fMin), fMin = 0; end
    if nargin < 5 || isempty(fMax), fMax = fs / 2; end

    nF   = nfft / 2 + 1;
    f    = (0:nF-1) * (fs / nfft);            % FFT bin centre frequencies

    hz2mel = @(x) 2595 * log10(1 + x / 700);
    melOfF = hz2mel(linspace(hz2mel(fMin), hz2mel(fMax), nMels + 2));
    pts    = 700 * (10 .^ (melOfF / 2595) - 1);   % back to Hz: nMels+2 points

    M = zeros(nMels, nF);
    for k = 1:nMels
        left = pts(k);  mid = pts(k+1);  right = pts(k+2);
        up   = (f - left) / (mid - left);
        dn   = (right - f) / (right - mid);
        tri  = max(min(up, dn), 0);
        tri(f < left)  = 0;
        tri(f > right) = 0;
        M(k, :) = tri;
    end
end
