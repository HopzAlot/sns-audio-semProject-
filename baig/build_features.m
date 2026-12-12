% Builds data/features/{train,val,test}.mat from data/clips.
root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root, 'common'), genpath(fullfile(root, 'baig')));
cfg = sns_config();
outDir = fullfile(root, 'data', 'features');
if ~exist(outDir, 'dir'), mkdir(outDir); end
rng(0);

splits = {'train', 'val', 'test'};
for si = 1:numel(splits)
    split = splits{si};
    specs = {}; labels = []; vecs = {}; files = {};
    for k = 1:numel(cfg.classes)
        cls = cfg.classes{k};
        wavs = dir(fullfile(root, 'data', 'clips', split, cls, '*.wav'));
        kinds = {'gain', 'timeshift', 'noise', 'pitch', 'stretch'};
        if strcmp(cls, 'noise'), kinds(strcmp(kinds, 'pitch')) = []; end

        for i = 1:numel(wavs)
            [raw, fs] = audioread(fullfile(wavs(i).folder, wavs(i).name));
            x = preprocess_audio(raw, fs, cfg);
            clips = {x};
            if strcmp(split, 'train')
                clips{2} = augment_audio(x, cfg, kinds{1 + mod(i-1, numel(kinds))});
            end
            for c = 1:numel(clips)
                specs{end+1}  = extract_logmel(clips{c}, cfg);          %#ok<SAGROW>
                f = extract_features(clips{c}, cfg);
                vecs{end+1}   = f.vec;                                  %#ok<SAGROW>
                labels(end+1) = k;                                      %#ok<SAGROW>
                files{end+1}  = [split '/' cls '/' wavs(i).name];       %#ok<SAGROW>
            end
        end
    end

    X = reshape(cat(3, specs{:}), cfg.nMels, cfg.nFrames, 1, []);
    y = uint8(labels(:));
    F = vertcat(vecs{:});
    files = files(:);
    stats = {'zcr', 'rms', 'energy'};
    featNames = {};
    for s = 1:3, featNames = [featNames, {[stats{s} '_mean'], [stats{s} '_std']}]; end %#ok<AGROW>
    featNames = [featNames, ...
        arrayfun(@(i) sprintf('mfcc%d_mean', i), 1:13, 'UniformOutput', false), ...
        arrayfun(@(i) sprintf('mfcc%d_std', i), 1:13, 'UniformOutput', false), ...
        arrayfun(@(i) sprintf('delta_mfcc%d_mean', i), 1:13, 'UniformOutput', false)];

    save(fullfile(outDir, [split '.mat']), 'X', 'y', 'F', 'featNames', 'files', '-v7');
    fprintf('wrote %s.mat: %d clips\n', split, numel(y));
end
