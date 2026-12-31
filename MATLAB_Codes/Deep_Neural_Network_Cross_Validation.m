
clc;
clear;
close all;

fprintf('========================================\n');
fprintf('DEEP NEURAL NETWORK 5-FOLD CROSS VALIDATION\n');
fprintf('========================================\n');

projectPath = 'C:\Users\zahra\Documents\Persian_Speech_Recognition_GMM_HMM';

load(fullfile(projectPath, 'MFCC_Features', ...
    'Neural_Network_Data.mat'));

numFolds = 5;
foldAccuracy = zeros(numFolds, 1);
predictions = zeros(10, 1);
actualLabels = Y(:);

for fold = 1:numFolds

    fprintf('\nProcessing Fold %d...\n', fold);

    testIndices = [fold, fold + 5];
    trainIndices = setdiff(1:10, testIndices);

    XTrain = X(trainIndices, :);
    YTrain = Y(trainIndices);

    XTest = X(testIndices, :);
    YTest = Y(testIndices);

    muFold = mean(XTrain, 1);
    sigmaFold = std(XTrain, 0, 1);
    sigmaFold(sigmaFold == 0) = 1;

    XTrainNorm = (XTrain - muFold) ./ sigmaFold;
    XTestNorm = (XTest - muFold) ./ sigmaFold;

    TTrain = zeros(2, length(YTrain));

    for i = 1:length(YTrain)
        TTrain(YTrain(i), i) = 1;
    end

    rng(fold);

    netFold = patternnet([16 8], 'trainscg');
    netFold.divideFcn = 'dividetrain';
    netFold.trainParam.epochs = 300;

    netFold = train(netFold, XTrainNorm', TTrain);

    outputs = netFold(XTestNorm');
    [~, predicted] = max(outputs, [], 1);

    predicted = predicted(:);

    predictions(testIndices) = predicted;

    foldAccuracy(fold) = ...
        mean(predicted == YTest(:)) * 100;

    fprintf('Fold %d Accuracy: %.2f%%\n', ...
        fold, foldAccuracy(fold));

end

C = confusionmat(actualLabels, predictions, ...
    'Order', [1 2]);

accuracy = sum(diag(C)) / sum(C(:)) * 100;

fprintf('\n========================================\n');
fprintf('FINAL CROSS VALIDATION RESULTS\n');
fprintf('========================================\n');

disp('Confusion Matrix:');
disp(C);

fprintf('Overall Accuracy: %.2f%%\n', accuracy);

fprintf('\nFold Accuracies:\n');
disp(foldAccuracy');

save(fullfile(projectPath, 'Results', ...
    'Deep_Neural_Network_CV_Results.mat'), ...
    'C', 'accuracy', 'foldAccuracy', ...
    'predictions', 'actualLabels');

fprintf('\nDeep Neural Network Cross Validation Completed.\n');
