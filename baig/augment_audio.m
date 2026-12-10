function xa = augment_audio(x, cfg, type)
% xa = augment_audio(x, cfg, type)
% One augmented copy of a preprocessed clip, length cfg.clipLen.
% type is one of:
%   'gain'      : random +/- 6 dB gain (peaks rescaled so we don't clip)
%   'timeshift' : circular shift of up to 0.5 s
%   'noise'     : add white noise at 20-30 dB SNR (relative to signal)
%   'pitch'     : shift pitch by +/- 2 semitones (via shammas/shift_pitch
%                 if present, else Audio Toolbox shiftPitch). Not applied
%                 to the noise class in build_features.m (brief: speech
%                 and music only)
%   'stretch'   : time-stretch 0.9-1.1x (interpolation factor)
%
% All outputs keep length cfg.clipLen and peak-normalise back to 0.95 so
% that the training-set log-mel statistics are stable.

    rng('shuffle');
    n = length(x);

    switch type
        case 'gain'
            db = 12 * rand - 6;                 % uniform in [-6, +6] dB
            xa = x * 10^(db/20);

        case 'timeshift'
            maxLags = round(0.5 * cfg.fs);  % 0.5 s of 16 kHz
            lag = randi([-maxLags, maxLags]);
            xa = circshift(x, lag);

        case 'noise'
            snrDB = 20 + 10*rand;            % 20 - 30 dB
            ps = mean(x.^2);
            pn = ps / 10^(snrDB/10);
            xa = x + sqrt(pn) * randn(size(x));

        case 'pitch'
            st = sign(rand - 0.5) * 2;      % +/- 2 semitones
            % Prefer Shammas's shift_pitch (once shipped, on the path);
            % fall back to the Audio Toolbox shiftPitch; as a last resort
            % resample-based pitch shift so a feature build never crashes.
            if exist('shift_pitch', 'file')
                xa = shift_pitch(x, cfg.fs, st, 'resample');
            elseif exist('shiftPitch', 'file')
                xa = shiftPitch(x, cfg.fs, st);
            else
                xa = pitchShiftResample(x, cfg.fs, st);
            end
            xa = pad_or_trim(xa, cfg.clipLen);

        case 'stretch'
            r = 0.9 + 0.2 * rand;           % 0.9 - 1.1 x
            % Resampling time-stretch: make the clip ~r times longer.
            % resample(x,L,G) scales duration by L/G ~= r; pitch shifts by
            % G/L ~= 1/r (slightly), which is acceptable for augmentation.
            % A pitch-preserving stretch would need a phase vocoder
            % (Shammas's shift_pitch 'phasevocoder'); not required here.
            L = 100;
            G = round(L / r);
            xa = resample(x, L, G);
            xa = pad_or_trim(xa, cfg.clipLen);

        otherwise
            error('augment_audio: unknown type %s', type);
    end

    % Re-normalise so the log-mel stats stay comparable across splits.
    xa = xa / (max(abs(xa)) + 1e-9);
    xa = 0.95 * xa;
end

function y = pad_or_trim(x, n)
    if length(x) < n
        nPad = n - length(x);
        y = [zeros(1, nPad/2) x zeros(1, nPad - nPad/2)];
    elseif length(x) > n
        y = x(1:n);
    else
        y = x;
    end
end

function xa = pitchShiftResample(x, fs, semitones)
% Fallback pitch shift: resample by 2^(s/12). Changes pitch AND duration
% (the "resample" pitch-shift method - same as Shammas's 'resample' option);
% the caller pads/trims back to the fixed clip length.
% resample(x, p, q) makes the clip p/q times longer; to raise pitch by
% factor we want the clip 1/factor times shorter, i.e. p/q = 1/factor.
    factor = 2 ^ (semitones / 12);
    L = 100;
    G = max(1, round(L / factor));
    xa = resample(x, G, L);    % +semitones -> shorter, higher pitch
end
