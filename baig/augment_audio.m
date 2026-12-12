function xa = augment_audio(x, cfg, type)
% One augmented copy: 'gain', 'timeshift', 'noise', 'pitch' or 'stretch'.
x = x(:).';
switch type
    case 'gain'
        xa = x * 10^((12*rand - 6)/20);          % +/- 6 dB
    case 'timeshift'
        lag = randi(round(0.5*cfg.fs) * [-1 1]);
        xa = circshift(x, [0 lag]);
    case 'noise'
        snrDb = 20 + 10*rand;
        xa = x + sqrt(mean(x.^2) / 10^(snrDb/10)) * randn(size(x));
    case 'pitch'
        st = 2 * sign(rand - 0.5);
        if exist('shift_pitch', 'file')
            xa = shift_pitch(x, cfg.fs, st, 'resample');
        else
            xa = resample(x, round(100 / 2^(st/12)), 100);
        end
    case 'stretch'
        r = 0.9 + 0.2*rand;
        xa = resample(x, 100, round(100/r));
    otherwise
        error('augment_audio: unknown type %s', type);
end
xa = xa(:).';
xa = [xa, zeros(1, cfg.clipLen - numel(xa))];
xa = xa(1:cfg.clipLen);
if strcmp(type, 'gain')
    xa = max(min(xa, 1), -1);                    % keep the level change
else
    xa = 0.95 * xa / (max(abs(xa)) + 1e-9);
end
end
