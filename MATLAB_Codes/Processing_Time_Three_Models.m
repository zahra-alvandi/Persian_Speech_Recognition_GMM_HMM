
clc;
clear;
close all;

fprintf('\n==========================================\n');
fprintf('THREE MODEL PROCESSING TIME EVALUATION\n');
fprintf('==========================================\n');

%% Project paths

projectPath = 'C:\Users\zahra\Documents\Persian_Speech_Recognition_GMM_HMM';

resultsPath = fullfile(projectPath,'Results');

datasetPath = fullfile(projectPath,'Dataset');

%% Load MFCC features

S = load(fullfile(projectPath,'MFCC_Features', ...
    'MFCC_Features.mat'));

features = S.features;

%% Load GMM-HMM model

G = load(fullfile(projectPath,'GMM_HMM_Recognition', ...
    'Final_GMM_HMM_Models.mat'));

FinalModels = G.FinalModels;

%% Load MLP model

M = load(fullfile(resultsPath, ...
    'Neural_Network_Initial_Results.mat'));

MLPNet = M.net;
MLPmu = M.mu;
MLPsigma = M.sigma;

%% Load Deep Neural Network model

D = load(fullfile(resultsPath, ...
    'Deep_Neural_Network_Initial_Results.mat'));

DeepNet = D.netDeep;
DeepMu = D.muDeep;
DeepSigma = D.sigmaDeep;

%% Prepare audio file list

classes = {'Salam','Khodahafez'};

audioPaths = {};

for c = 1:2

    currentClass = classes{c};

    currentData = features.(currentClass);

    for k = 1:numel(currentData)

        fileName = currentData(k).FileName;

        audioPath = fullfile(datasetPath, ...
            currentClass, fileName);

        if ~isfile(audioPath)
            error('Audio file not found: %s',audioPath);
        end

        audioPaths{end+1,1} = audioPath;

    end
end

numSamples = numel(audioPaths);

fprintf('\nNumber of audio samples: %d\n',numSamples);

%% Timing settings

fsTarget = 16000;

numRepeats = 5;

GMMTime = zeros(numSamples,1);
MLPTime = zeros(numSamples,1);
DeepTime = zeros(numSamples,1);

%% Processing time evaluation

for i = 1:numSamples

    audioPath = audioPaths{i};

    fprintf('\nProcessing sample %d of %d\n',i,numSamples);

    for r = 1:numRepeats

        %% GMM-HMM

        tic;

        [x,fs] = audioread(audioPath);

        if size(x,2) > 1
            x = mean(x,2);
        end

        if fs ~= fsTarget
            x = resample(x,fsTarget,fs);
        end

        x = x - mean(x);

        if max(abs(x)) > 0
            x = x ./ max(abs(x));
        end

        coeffs = mfcc(x,fsTarget,'NumCoeffs',13);

        score1 = calculateHMMScore(coeffs,FinalModels.Salam);
        score2 = calculateHMMScore(coeffs,FinalModels.Khodahafez);

        [~,predictionGMM] = max([score1 score2]);

        elapsed = toc;

        GMMTime(i) = GMMTime(i) + elapsed;

        %% MLP Neural Network

        tic;

        [x,fs] = audioread(audioPath);

        if size(x,2) > 1
            x = mean(x,2);
        end

        if fs ~= fsTarget
            x = resample(x,fsTarget,fs);
        end

        x = x - mean(x);

        if max(abs(x)) > 0
            x = x ./ max(abs(x));
        end

        coeffs = mfcc(x,fsTarget,'NumCoeffs',13);

        featureVector = [mean(coeffs,1), ...
            std(coeffs,0,1)]';

        normalizedMLP = (featureVector - MLPmu(:)) ./ ...
            max(MLPsigma(:),eps);

        outputMLP = MLPNet(normalizedMLP);

        [~,predictionMLP] = max(outputMLP);

        elapsed = toc;

        MLPTime(i) = MLPTime(i) + elapsed;

        %% Deep Neural Network

        tic;

        [x,fs] = audioread(audioPath);

        if size(x,2) > 1
            x = mean(x,2);
        end

        if fs ~= fsTarget
            x = resample(x,fsTarget,fs);
        end

        x = x - mean(x);

        if max(abs(x)) > 0
            x = x ./ max(abs(x));
        end

        coeffs = mfcc(x,fsTarget,'NumCoeffs',13);

        featureVector = [mean(coeffs,1), ...
            std(coeffs,0,1)]';

        normalizedDeep = (featureVector - DeepMu(:)) ./ ...
            max(DeepSigma(:),eps);

        outputDeep = DeepNet(normalizedDeep);

        [~,predictionDeep] = max(outputDeep);

        elapsed = toc;

        DeepTime(i) = DeepTime(i) + elapsed;

    end
end

%% Calculate average processing times

GMMTime = GMMTime / numRepeats;
MLPTime = MLPTime / numRepeats;
DeepTime = DeepTime / numRepeats;

Method = {'GMM-HMM'; ...
          'MLP Neural Network'; ...
          'Deep Neural Network'};

TotalTime = [sum(GMMTime); ...
             sum(MLPTime); ...
             sum(DeepTime)];

AverageTime = [mean(GMMTime); ...
               mean(MLPTime); ...
               mean(DeepTime)];

ProcessingResults = table(Method,TotalTime,AverageTime, ...
    'VariableNames', ...
    {'Method','TotalTime_sec','AverageTime_sec'});

%% Display results

fprintf('\n==========================================\n');
fprintf('PROCESSING TIME RESULTS\n');
fprintf('==========================================\n');

disp(ProcessingResults);

%% Save results

save(fullfile(resultsPath, ...
    'Processing_Time_Three_Models.mat'), ...
    'ProcessingResults','GMMTime','MLPTime','DeepTime');

writetable(ProcessingResults, ...
    fullfile(resultsPath,'Processing_Time_Three_Models.xlsx'));

fprintf('\nThree-model processing time evaluation saved successfully.\n');

%% HMM Forward scoring function

function totalScore = calculateHMMScore(sequence,model)

    numFrames = size(sequence,1);

    numStates = numel(model.GMM);

    logEmission = zeros(numStates,numFrames);

    for s = 1:numStates

        gm = model.GMM{s};

        p = pdf(gm,sequence);

        logEmission(s,:) = log(max(p',realmin));

    end

    logA = log(max(model.A,realmin));

    logPi = log(max(model.pi(:),realmin));

    alpha = zeros(numStates,numFrames);

    alpha(:,1) = logPi + logEmission(:,1);

    for t = 2:numFrames

        for s = 1:numStates

            values = alpha(:,t-1) + logA(:,s);

            m = max(values);

            alpha(s,t) = m + log(sum(exp(values-m))) ...
                + logEmission(s,t);

        end
    end

    totalScore = max(alpha(:,end));

end
