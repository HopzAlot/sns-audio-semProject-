% build_features.m - build data/features/{train,val,test}.mat
%
% Loop over every clip in data/clips/{train,val,test}/{speech,music,noise}/,
% preprocess it, extract the log-mel spectrogram and the 45-dim summary
% vector, and save one -v7 .mat per split in the exact layout of README
% sec 4.2 (no categorical, no string, no tables - plain arrays and
% cellstr, so Python's scipy.io.loadmat reads it back cleanly).
%
% Run from the repo root:
%   addpath(genpath('common')); addpath(genpath('baig'));
%   build_features
%
% Output per split (variable -> shape):
%   X         (64, 198, 1, N)  single   log-mel spectrograms
%   y         (N, 1)           uint8    1/2/3
%   F         (N, 45)          double   summary vector
%   featNames (1, 45)          cellstr  column names for F
%   files     (N, 1)           cellstr  relative path of the source clip
%
% Training split gets one augmented copy per clip (brief: train only).
% NOTE: local functions at the end of this script need MATLAB R2016b or
% later (everyone in the group has a current license, so this is fine).

root = fileparts(fileparts(mfilename('fullpath')));   % .../sns-audio
root = cd(root);
cfg = sns_config();
featsDir = fullfile(root, 'data', 'features');
mkdir(featsDir);

nM = cfg.nMels; nF = cfg.nFrames;

for si = 1:3
    S = {'train','val','test'}{si};
    clsRoot = fullfile(root, 'data', 'clips', S);
    if ~exist(clsRoot, 'dir'), error('missing clips dir %s', clsRoot); end

    X = {}; Y = {}; F = {}; Files = {};
    for k = 1:3
        cls = cfg.classes{k};
        cdir = fullfile(clsRoot, cls);
        if ~exist(cdir, 'dir')
            warning('build_features: no clips for %s/%s, skipping', S, cls);
            continue;
        end
        wavs = dir(fullfile(cdir, '*.wav'));
        for i = 1:numel(wavs)
            [xRaw, fsRaw] = audioread(fullfile(cdir, wavs(i).name));
            x = preprocess_audio(xRaw, fsRaw, cfg);

            rel = [S '/' cls '/' wavs(i).name];
            [X, Y, F, Files] = addClip(X, Y, F, Files, x, k, rel, cfg);

            if strcmp(S, 'train')
                % One augmented copy per clip (brief: training split only).
                % Pitch augmentation applies to speech/music only; noise
                % cycles the four non-pitch variants.
                if strcmp(cls, 'noise')
                    kind = {'gain','timeshift','noise','stretch'}{1 + mod(i-1, 4)};
                else
                    kind = {'gain','timeshift','noise','pitch','stretch'}{1 + mod(i-1, 5)};
                end
                xa = augment_audio(x, cfg, kind);
                [X, Y, F, Files] = addClip(X, Y, F, Files, xa, k, rel, cfg);
            end
            fprintf('%s %s clip %d/%d\n', S, cls, i, numel(wavs));
        end
    end

    % assemble cells into canonical shapes
    N = numel(X);
    X3 = zeros(nM, nF, 1, N, 'single');
    for j = 1:N
        X3(:, :, 1, j) = X{j};
    end
    X   = X3;
    y   = uint8([Y{:}])';
    F   = [F{:}];
    files   = cell(N, 1);
    for j = 1:N, files{j} = char(Files{j}); end
    featNames = featNameCell();

    save(fullfile(featsDir, [S '.mat']), 'X', 'y', 'F', 'featNames', 'files', '-v7');

    counts = [sum(y == 1), sum(y == 2), sum(y == 3)];
    fprintf('wrote %s: %d clips  [speech %d, music %d, noise %d]\n', ...
            S, N, counts(1), counts(2), counts(3));
end

% =====================================================================
% local functions
% =====================================================================
function [X, Y, F, Files] = addClip(X, Y, F, Files, x, label, rel, cfg)
% Append one processed clip's features to the running cells.
    X{end + 1}    = extract_logmel(x, cfg);        %#ok<AGROW>
    Y{end + 1}    = uint8(label);                 %#ok<AGROW>
    F{end + 1}    = extract_features(x, cfg).vec;  %#ok<AGROW>
    Files{end+1}  = rel;                           %#ok<AGROW>
end

function nm = featNameCell()
    base = {'zcr_mean','zcr_std','rms_mean','rms_std','energy_mean','energy_std'};
    m    = cellfun(@(i) ['mfcc' num2str(i) '_mean'],   (1:13)', 'UniformOutput', false);
    s    = cellfun(@(i) ['mfcc' num2str(i) '_std'],     (1:13)', 'UniformOutput', false);
    d    = cellfun(@(i) ['delta_mfcc' num2str(i) '_mean'], (1:13)', 'UniformOutput', false);
    nm = [base, m, s, d];   % 6 + 13 + 13 + 13 = 45
end
