% Filter responses and a before/after spectrogram, saved to results/baig.
root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root, 'common'), genpath(fullfile(root, 'baig')));
cfg = sns_config();
figDir = fullfile(root, 'results', 'baig');
if ~exist(figDir, 'dir'), mkdir(figDir); end

W = cfg.fs/2;
keys   = {'lp', 'hp', 'bp'};
titles = {'Low-pass 7.5 kHz', 'High-pass 50 Hz', 'Band-pass 50 Hz - 7.5 kHz'};
[b{1}, a{1}] = butter(4, 7500/W);
[b{2}, a{2}] = butter(4, 50/W, 'high');
[b{3}, a{3}] = butter(4, [50 7500]/W, 'bandpass');

for i = 1:3
    [H, f] = freqz(b{i}, a{i}, 4096, cfg.fs);
    fig = figure('Visible', 'off');
    subplot(1, 2, 1); plot(f, 20*log10(abs(H) + eps)); ylim([-100 5]);
    xlabel('Hz'); ylabel('dB'); title(titles{i}); grid on;
    subplot(1, 2, 2); plot(f, angle(H)*180/pi);
    xlabel('Hz'); ylabel('deg'); title('Phase'); grid on;
    print(fig, fullfile(figDir, ['filters_' keys{i} '.png']), '-dpng', '-r150');
    close(fig);
end

wavs = dir(fullfile(root, 'data', 'clips', 'val', 'speech', '*.wav'));
if isempty(wavs), error('no speech clips in data/clips/val'); end
[raw, fs] = audioread(fullfile(wavs(1).folder, wavs(1).name));
x = preprocess_audio(raw, fs, cfg);
fig = figure('Visible', 'off');
subplot(2, 1, 1); spectrogram(raw(:,1), 400, 240, 512, fs, 'yaxis'); title('Before');
subplot(2, 1, 2); spectrogram(x, 400, 240, 512, cfg.fs, 'yaxis'); title('After');
print(fig, fullfile(figDir, 'before_after_spec.png'), '-dpng', '-r150');
close(fig);
