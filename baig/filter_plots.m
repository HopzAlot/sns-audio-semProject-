% filter_plots.m - filter study for the report (TASKS_Baig step 4)
% Plots the magnitude/phase response of the LPF, HPF and BPF used in
% preprocess_audio, plus a before/after spectrogram of one clip.
%
% Run from the repo root:
%   addpath(genpath('common')); addpath(genpath('baig'));
%   filter_plots
% Outputs: results/baig/filters_lp.png, _hp.png, _bp.png, before_after_spec.png

cfg = sns_config();
root = fileparts(fileparts(mfilename('fullpath')));
root = cd(root);
figDir = fullfile(root, 'results', 'baig');
mkdir(figDir);

W = cfg.fs / 2;                       % normalise for butter()
[b_lp, a_lp] = butter(4, 7500 / W);
[b_hp, a_hp] = butter(4, 50   / W, 'high');
[b_bp, a_bp] = butter(4, [50 7500] / W, 'bandpass');

cases = struct( ...
    'lp', {b_lp, a_lp, 'Low-pass  7.5 kHz, 4th-order Butterworth'}, ...
    'hp', {b_hp, a_hp, 'High-pass  50 Hz, 4th-order Butterworth'}, ...
    'bp', {b_bp, a_bp, 'Band-pass  50 Hz - 7.5 kHz, 4th-order Butterworth'});

for i = 1:3
    key = fieldnames(cases)(i);
    [b, a, titleStr] = deal(cases.(key));
    [H, f] = freqz(b, a, 4096, cfg.fs);

    figure('visible', 'off');
    tiledlayout(1, 2, 'TileSpacing', 'compact');
    nexttile;
    plot(f, 20*log10(abs(H) + eps), 'b', 'LineWidth', 1.2);
    xlabel('Hz'); ylabel('dB'); title(titleStr);
    ylim([-100 5]); grid on;
    xline(50, 'k--', '50 Hz'); xline(7500, 'k--', '7.5 kHz');
    nexttile;
    plot(f, angle(H) * 180 / pi, 'b', 'LineWidth', 1.2);
    xlabel('Hz'); ylabel('deg'); title('Phase');
    ylim([-180 180]); grid on;

    print(gcf, [figDir, '/filters_' key '.png'], '-r150');
    close(gcf);
    fprintf('wrote filters_%s.png\n', key);
end

% before / after spectrogram of one clip (first val speech clip if present;
% otherwise a generated noisy sine so the figure still works)
wavDir = fullfile(root, 'data', 'clips', 'val', 'speech');
wavFiles = dir(fullfile(wavDir, '*.wav'));
if ~isempty(wavFiles)
    [xRaw, fsRaw] = audioread(fullfile(wavDir, wavFiles(1).name));
else
    t = (0:cfg.fs*2-1)' / cfg.fs;
    xRaw = sin(2*pi*440*t) + 0.05*randn(size(t)) + 0.5*sin(2*pi*60*t);
    fsRaw = cfg.fs;
end
x = preprocess_audio(xRaw, fsRaw, cfg);

figure('visible', 'off');
tiledplot(1, 2, 'Layout', 'vertical');
spec(xRaw, 'Fs', fsRaw, 'NFFTLength', 512, 'NumSegments', 4);
title('Before (raw)'); ylabel('dB/Hz');
spec(x, 'Fs', cfg.fs, 'NFFTLength', 512, 'NumSegments', 4);
title('After band-pass 50-7.5 kHz + normalise'); ylabel('dB/Hz');
print(gcf, [figDir, '/before_after_spec.png'], '-r150');
close(gcf);
fprintf('wrote before_after_spec.png\n');
