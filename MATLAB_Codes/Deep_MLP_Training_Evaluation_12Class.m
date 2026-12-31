
clc;
clear;
close all;

projectPath = 'C:\Users\zahra\Documents\Persian_Speech_Recognition_GMM_HMM';

dataPath = fullfile(projectPath,'Results','12Class', ...
    'Dataset_Split_12Class.mat');

outputFolder = fullfile(projectPath,'Results','12Class');
modelFolder = fullfile(projectPath,'Neural_Network_Model','Deep_MLP_12Class');

if ~exist(modelFolder,'dir')
    mkdir(modelFolder);
end

load(dataPath,'trainFeatures','trainLabels', ...
    'testFeatures','testLabels','classNames');

numClasses = numel(classNames);
numTrain = numel(trainFeatures);
numTest = numel(testFeatures);

% Extract mean and standard deviation features
XTrain = zeros(28,numTrain);
XTest = zeros(28,numTest);

for i = 1:numTrain
    X = trainFeatures{i};
    XTrain(:,i) = [mean(X,1), std(X,0,1)]';
end

for i = 1:numTest
    X = testFeatures{i};
    XTest(:,i) = [mean(X,1), std(X,0,1)]';
end

% Convert labels to numeric class indices
[~,trainIdx] = ismember(trainLabels,classNames);
[~,testIdx] = ismember(testLabels,classNames);

if any(trainIdx==0) || any(testIdx==0)
    error('Some labels do not match classNames.');
end

TTrain = full(ind2vec(trainIdx'));

% Train Deep MLP
rng(42);

net = patternnet([64 32],'trainscg');

net.divideFcn = 'dividetrain';
net.performFcn = 'crossentropy';
net.trainParam.epochs = 300;
net.trainParam.showWindow = true;

fprintf('DEEP MLP TRAINING - 12 CLASSES\n');
fprintf('===============================\n');

[net,tr] = train(net,XTrain,TTrain);

% Test the network
Y = net(XTest);
[~,predIdx] = max(Y,[],1);

predIdx = predIdx(:);

C = confusionmat(testIdx,predIdx,'Order',1:numClasses);

accuracy = sum(diag(C))/sum(C(:))*100;

fprintf('\nConfusion Matrix:\n');
disp(C);

fprintf('Overall Accuracy: %.2f %%\n',accuracy);

% Calculate performance metrics
precision = zeros(numClasses,1);
sensitivity = zeros(numClasses,1);
specificity = zeros(numClasses,1);
f1Score = zeros(numClasses,1);

for k = 1:numClasses

    TP = C(k,k);
    FP = sum(C(:,k))-TP;
    FN = sum(C(k,:))-TP;
    TN = sum(C(:))-TP-FP-FN;

    precision(k) = TP/(TP+FP+eps);
    sensitivity(k) = TP/(TP+FN+eps);
    specificity(k) = TN/(TN+FP+eps);

    f1Score(k) = 2*precision(k)*sensitivity(k) / ...
        (precision(k)+sensitivity(k)+eps);

end

predictedLabels = classNames(predIdx)';
trueLabels = testLabels(:);

Results.ClassNames = classNames;
Results.ConfusionMatrix = C;
Results.Accuracy = accuracy;
Results.Precision = precision*100;
Results.Sensitivity = sensitivity*100;
Results.Specificity = specificity*100;
Results.F1Score = f1Score*100;
Results.PredictedLabels = predictedLabels;
Results.TrueLabels = trueLabels;

save(fullfile(modelFolder,'Deep_MLP_Model_12Class.mat'), ...
    'net','tr','-v7.3');

save(fullfile(outputFolder,'Deep_MLP_Results_12Class.mat'), ...
    'Results','-v7.3');

figure;
confusionchart(C,classNames);
title('12-Class Deep MLP Confusion Matrix');

saveas(gcf,fullfile(outputFolder, ...
    'Deep_MLP_Confusion_Matrix_12Class.png'));

fprintf('\nDeep MLP training and evaluation completed successfully!\n');
