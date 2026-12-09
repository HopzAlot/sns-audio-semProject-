% common/sns_config.m  (shared by everyone; change only by group agreement)
function cfg = sns_config()
cfg.fs        = 16000;
cfg.clipSec   = 2.0;
cfg.clipLen   = 32000;
cfg.winLen    = 400;          % 25 ms
cfg.hopLen    = 160;          % 10 ms
cfg.nfft      = 512;
cfg.nMels     = 64;
cfg.nMfcc     = 13;
cfg.nFrames   = 198;
cfg.classes   = {'speech','music','noise'};   % index = label number
cfg.root      = fileparts(fileparts(mfilename('fullpath')));
cfg.python    = getenv('SNS_PYTHON');          % path to python with torch installed
if isempty(cfg.python), cfg.python = 'python'; end
end
