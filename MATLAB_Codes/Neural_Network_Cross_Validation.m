clc;
clear;
close all;

projectPath = pwd;

load(fullfile(projectPath,'MFCC_Features', ...
    'Neural_Network_Data.mat'));

numFolds = 5;
numSamples = size(X,1);

predictions = zeros(numSamples,1);
foldAccuracy = zeros(numFolds,1);

for fold = 1:numFolds

    fprintf('\n========== Fold %d ==========\n',fold);

    % One Salam and one Khodahafez recording for testing
    testIdx = [fold, fold+5];

    trainIdx = setdiff(1:numSamples,testIdx);

    XTrain = X(trainIdx,:);
    YTrain = Y(trainIdx);

    XTest = X(testIdx,:);
    YTest = Y(testIdx);

    % Normalize using training data only
    mu = mean(XTrain,1);
    sigma = std(XTrain,0,1);
    sigma(sigma == 0) = 1;

    XTrainNorm = (XTrain-mu)./sigma;
    XTestNorm = (XTest-mu)./sigma;

    % One-hot encoding
    TTrain = zeros(2,numel(YTrain));

    for i = 1:numel(YTrain)
        TTrain(YTrain(i),i) = 1;
    end

    % Create and train neural network
    rng(1);

    net = patternnet(3,'trainscg');
    net.divideFcn = 'dividetrain';
    net.trainParam.epochs = 300;
    net.trainParam.showWindow = false;

    net = train(net,XTrainNorm',TTrain);

    % Predict test samples
    outputs = net(XTestNorm');

    [~,predictedLabels] = max(outputs,[],1);
    predictedLabels = predictedLabels';

    predictions(testIdx) = predictedLabels;

    foldAccuracy(fold) = ...
        mean(predictedLabels == YTest)*100;

    fprintf('Actual labels: ');
    disp(YTest');

    fprintf('Predicted labels: ');
    disp(predictedLabels');

    fprintf('Fold Accuracy: %.2f%%\n', ...
        foldAccuracy(fold));

end

% Overall confusion matrix
C = confusionmat(Y,predictions);

accuracy = mean(Y == predictions)*100;

fprintf('\n========== Final Results ==========\n');

disp('Confusion Matrix:');
disp(C);

fprintf('Overall Accuracy: %.2f%%\n',accuracy);

% Save results
save(fullfile(projectPath,'Results', ...
    'Neural_Network_Cross_Validation_Results.mat'), ...
    'predictions','foldAccuracy','C','accuracy');

disp('5-Fold Neural Network Evaluation Completed.');