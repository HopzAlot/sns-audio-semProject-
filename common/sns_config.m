% SNS_CONFIG  Shared parameters for the SNS audio classification project.
% Usage: cfg = sns_config();
function cfg = sns_config()
cfg.fs        = 16000;          % sample rate (Hz), mono
cfg.clipSec   = 2.0;            % clip length (s)
cfg.clipLen   = 32000;          % samples per clip
cfg.winMs     = 25;             % Hamming window (ms)
cfg.hopMs     = 10;             % hop (ms)
cfg.winLen    = round(cfg.fs*cfg.winMs/1000);   % 400
cfg.hopLen    = round(cfg.fs*cfg.hopMs/1000);   % 160
cfg.nfft      = 512;
cfg.nMels     = 64;
cfg.nFrames   = 198;
cfg.nMfcc     = 13;
cfg.labels    = {'speech','music','noise'};     % 1,2,3
cfg.split     = [0.70 0.15 0.15];               % by source recording
cfg.featDir   = fullfile('data','features');
end
