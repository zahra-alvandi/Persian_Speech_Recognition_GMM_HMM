clc;
clear;

projectPath = pwd;

load(fullfile(projectPath,'GMM_HMM_Recognition', ...
    'Final_GMM_HMM_Models.mat'));

testFiles = {
    fullfile(projectPath,'Raw_Audio','New_Test','New_Salam_Trimmed.wav')
    fullfile(projectPath,'Raw_Audio','New_Test','New_Khodahafez_Trimmed.wav')
};

classNames = {'Salam','Khodahafez'};

for f = 1:numel(testFiles)

    [x,fs] = audioread(testFiles{f});

    % Convert stereo to mono
    if size(x,2) > 1
        x = mean(x,2);
    end

    % Resample to 16000 Hz
    if fs ~= 16000
        x = resample(x,16000,fs);
        fs = 16000;
    end

    % Remove DC component
    x = x - mean(x);

    % Normalize amplitude
    x = x / (max(abs(x)) + eps);

    % Extract MFCC
    features = mfcc(x,fs,'NumCoeffs',13);

    fprintf('\n====================================\n');
    fprintf('Testing: %s\n',testFiles{f});
    fprintf('MFCC frames: %d\n',size(features,1));

    scores = zeros(1,2);

    for c = 1:2

        model = FinalModels.(classNames{c});

        A = model.A;
        pi0 = model.pi;
        gmms = model.GMM;

        numStates = size(A,1);
        T = size(features,1);

        B = zeros(numStates,T);

        for s = 1:numStates
            B(s,:) = log(max(pdf(gmms{s},features),realmin));
        end

        alpha = zeros(numStates,T);

        alpha(:,1) = log(pi0(:)) + B(:,1);

        for t = 2:T
            for s = 1:numStates
                alpha(s,t) = B(s,t) + ...
                    logsumexp(log(A(:,s)) + alpha(:,t-1));
            end
        end

        scores(c) = logsumexp(alpha(:,T));

    end

    fprintf('Salam score: %.4f\n',scores(1));
    fprintf('Khodahafez score: %.4f\n',scores(2));

    [~,idx] = max(scores);

    fprintf('Predicted word: %s\n',classNames{idx});

end

function y = logsumexp(x)

    m = max(x);

    if isinf(m)
        y = m;
    else
        y = m + log(sum(exp(x-m)));
    end

end