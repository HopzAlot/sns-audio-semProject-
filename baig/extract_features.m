function f = extract_features(x, cfg)
% f = extract_features(x, cfg)
% Hand-crafted summary of one 32000-sample, 16 kHz clip.
%
% Per frame (400-sample Hamming window, 160-sample hop - same as
% extract_logmel, so the frame count is 198):
%   - ZCR     : count of zero-crossings in the window / frame length
%   - RMS     : root-mean-square of the windowed frame
%   - energy  : sum of squares of the windowed frame
%   - 13 MFCCs: from dsp/mfcc_extract.m (shared mel filterbank)
%
% Then a 1 x 45 clip-level summary, in the order fixed by README sec 4.2
% (column names in featNames, written to the .mat by build_features.m):
%   cols  1: 6  mean + std of ZCR, RMS, energy over frames
%   cols  7:32 mean + std of each of the 13 MFCCs
%   cols 33:45 mean of the 13 delta-MFCC series
%
% f is returned as a struct:
%   f.zcr, f.rms, f.energy   1 x T per-frame values
%   f.mfcc                  13 x T
%   f.deltaMfcc             13 x T
%   f.vec                   1 x 45 clip summary (double)

    win = hamming(cfg.winLen, 'periodic')';
    nT  = 1 + floor((cfg.clipLen - cfg.winLen) / cfg.hopLen);

    zcr    = zeros(1, nT);
    rms    = zeros(1, nT);
    energy = zeros(1, nT);

    for t = 1:nT
        s = x((t-1)*cfg.hopLen + 1 : t*cfg.hopLen + cfg.winLen - 1) .* win;
        d = s .* circshift(s, 1);                    % x(n)*x(n-1) sign test
        zcr(t)    = sum(d < 0);                       % a crossing per pair
        rms(t)    = sqrt(mean(s.^2));
        energy(t) = sum(s.^2);
    end

    [mfcc, deltaMfcc, ~] = mfcc_extract(x, cfg.fs, cfg);
    % mfcc_extract uses the same framing as the loop above, so its frame
    % count is nT. Defensively pad/truncate just in case configs drift.
    mfcc = trim_or_pad(mfcc, cfg.nMfcc, nT);
    deltaMfcc = trim_or_pad(deltaMfcc, cfg.nMfcc, nT);

    f.zcr = zcr; f.rms = rms; f.energy = energy;
    f.mfcc = mfcc; f.deltaMfcc = deltaMfcc;

    mZ = mean(zcr); sZ = std(zcr);
    mR = mean(rms); sR = std(rms);
    mE = mean(energy); sE = std(energy);
    mF = mean(mfcc, 2);    % 13 x 1, mean over frames
    sF = std(mfcc, 0, 2);  % 13 x 1, std over frames
    dF = mean(deltaMfcc, 2);

    f.vec = [mZ, sZ, mR, sR, mE, sE, ...
             mF', sF', ...
             dF'];          % 6 + 26 + 13 = 45
end

function M = trim_or_pad(M, nRows, nT)
% Pad or truncate M (nRows x T2) to nRows x nT on the frame axis.
    T2 = size(M, 2);
    if T2 < nT
        M = [M, zeros(nRows, nT - T2)];
    elseif T2 > nT
        M = M(:, 1:nT);
    end
end
