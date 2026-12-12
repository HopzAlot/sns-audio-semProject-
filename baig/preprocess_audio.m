function y = preprocess_audio(x, fsIn, cfg)
% Mono, 16 kHz, 50-7500 Hz band-pass, peak 0.95, exactly 2 s (row vector).
x = double(x);
if ~isvector(x)
    if size(x, 1) < size(x, 2), x = x.'; end   % samples x channels
    x = mean(x, 2);
end
x = x(:).';
x = x / (max(abs(x)) + 1e-12);
x = resample(x, cfg.fs, fsIn);

[b, a] = butter(4, [50 7500] / (cfg.fs/2), 'bandpass');
x = filtfilt(b, a, x);                        % zero phase
x = 0.95 * x / (max(abs(x)) + 1e-12);

if numel(x) < cfg.clipLen
    nPad = cfg.clipLen - numel(x);
    y = [zeros(1, floor(nPad/2)), x, zeros(1, ceil(nPad/2))];
else
    y = x(1:cfg.clipLen);
end
end
