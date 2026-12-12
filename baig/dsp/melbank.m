function M = melbank(fs, nfft, nMels, fMin, fMax)
% Triangular mel filterbank (HTK scale), nMels x (nfft/2+1).
if nargin < 4 || isempty(fMin), fMin = 0; end
if nargin < 5 || isempty(fMax), fMax = fs/2; end

f      = (0:nfft/2) * (fs/nfft);
hz2mel = @(h) 2595 * log10(1 + h/700);
mel    = linspace(hz2mel(fMin), hz2mel(fMax), nMels + 2);
pts    = 700 * (10.^(mel/2595) - 1);

M = zeros(nMels, numel(f));
for k = 1:nMels
    up = (f - pts(k)) / (pts(k+1) - pts(k));
    dn = (pts(k+2) - f) / (pts(k+2) - pts(k+1));
    M(k, :) = max(min(up, dn), 0);
end
end
