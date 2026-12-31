clc;
clear;
close all;

fprintf('====================================\n');
fprintf('DEEP NEURAL NETWORK TRAINING\n');
fprintf('====================================\n');

projectPath = 'C:\Users\zahra\Documents\Persian_Speech_Recognition_GMM_HMM';

load(fullfile(projectPath, 'MFCC_Features', ...
    'Neural_Network_Data.mat'));

load(fullfile(projectPath, 'MFCC_Features', ...
    'Neural_Network_Split.mat'));

XTrain = X(trainIndices, :);
YTrain = Y(trainIndices);

XTest = X(testIndices, :);
YTest = Y(testIndices);

muDeep = mean(XTrain, 1);
sigmaDeep = std(XTrain, 0, 1);
sigmaDeep(sigmaDeep == 0) = 1;

XTrainNorm = (XTrain - muDeep) ./ sigmaDeep;
XTestNorm = (XTest - muDeep) ./ sigmaDeep;

TTrain = zeros(2, length(YTrain));

for i = 1:length(YTrain)
    TTrain(YTrain(i), i) = 1;
end

rng(1);

netDeep = patternnet([16 8], 'trainscg');

netDeep.divideFcn = 'dividetrain';
netDeep.trainParam.epochs = 300;

fprintf('Training Deep Neural Network...\n');

[netDeep, trDeep] = train(netDeep, ...
    XTrainNorm', TTrain);

outputsDeep = netDeep(XTestNorm');

[~, predictedLabelsDeep] = max(outputsDeep, [], 1);

predictedLabelsDeep = predictedLabelsDeep';

accuracyDeep = mean(predictedLabelsDeep == YTest) * 100;

fprintf('\nActual Labels:\n');
disp(YTest');

fprintf('Predicted Labels:\n');
disp(predictedLabelsDeep');

fprintf('Deep Neural Network Accuracy: %.2f%%\n', ...
    accuracyDeep);

save(fullfile(projectPath, 'Results', ...
    'Deep_Neural_Network_Initial_Results.mat'), ...
    'netDeep', 'muDeep', 'sigmaDeep', ...
    'YTest', 'predictedLabelsDeep', ...
    'outputsDeep', 'accuracyDeep', 'trDeep');

fprintf('\nDeep Neural Network training completed.\n');