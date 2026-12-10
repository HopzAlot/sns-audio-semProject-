function y = preprocess_audio(x, fsIn, cfg)
% y = preprocess_audio(x, fsIn, cfg)
% Cleans one recording and returns a 2 s (32000-sample), 16 kHz, monaural,
% peak-normalised, band-limited signal. Signature fixed by README sec 4.3.
%
%   x    : input signal (any length; mono, or 2-channel stereo)
%   fsIn : its sample rate in Hz
%   cfg  : sns_config()
%   y    : 1 x 32000 double in [-0.95, 0.95]
%
% Chain (each step is in the brief's "preprocessing" checklist):
%   1. stereo -> mono (channel average)
%   2. resample to cfg.fs with anti-aliasing (resample does the LPF for you)
%   3. band-pass 50 Hz - 7.5 kHz, 4th-order Butterworth, zero phase (filtfilt)
%   4. peak normalise to 0.95
%   5. pad (centre, with silence) or trim to exactly cfg.clipLen samples

    if ndims(x) == 3,                       % wavread gives channels x samples
        x = squeeze(x);
    end
    if iscolumn(x), x = x'; end

    if ndims(x) == 2 && size(x,1) > 1,     % 2 x N stereo -> mono
        x = mean(x, 1);
    end
    x = x(:)';
    x = double(x) / max(abs(x));            % robustness: rescale to full scale

    % -- 2. resample to 16 kHz -------------------------------------------------
    x = resample(x, cfg.fs, fsIn);

    % -- 3. band-pass 50 Hz - 7.5 kHz ----------------------------------------
    % 4th-order Butterworth; filtfilt = forward + backward => zero phase,
    % and the transition band is ~4x sharper than a single pass.
    % 50 Hz removes rumble / mains hum / DC; 7.5 kHz keeps the band useful
    % for speech (most energy < 5 kHz) and leaves margin below the 8 kHz
    % Nyquist limit for 16 kHz sampling (anti-aliasing headroom).
    [b, a] = butter(4, [50 7500] / (cfg.fs / 2), 'bandpass');
    x = filtfilt(b, a, x);

    % -- 4. peak normalise -----------------------------------------------------
    pk = max(abs(x));
    if pk > 0, x = 0.95 * x / pk; end

    % -- 5. pad / trim to exactly cfg.clipLen ----------------------------------
    if length(x) < cfg.clipLen
        nPad = cfg.clipLen - length(x);
        x = [zeros(1, nPad/2) x zeros(1, nPad - nPad/2)];
    else
        x = x(1:cfg.clipLen);
    end
end
