clc;
clear;

projectPath = 'C:\Users\zahra\Documents\Persian_Speech_Recognition_GMM_HMM';

dataPath = fullfile(projectPath,'Results','12Class', ...
    'Dataset_Split_12Class.mat');

modelPath = fullfile(projectPath,'GMM_Model','GMM_HMM_12Class', ...
    'Final_GMM_HMM_Models_12Class.mat');

outputFolder = fullfile(projectPath,'Results','12Class');

load(dataPath,'testFeatures','testLabels','classNames');
load(modelPath,'FinalModels');

numClasses = numel(classNames);
numTest = numel(testFeatures);

predictedLabels = cell(numTest,1);
scores = zeros(numTest,numClasses);

fprintf('GMM-HMM EVALUATION - 12 CLASSES\n');
fprintf('================================\n');

for i = 1:numTest

    X = testFeatures{i};

    for k = 1:numClasses

        model = FinalModels{k};

        logB = zeros(size(X,1),3);

        for s = 1:3
            logB(:,s) = log(pdf(model.States(s).GMM,X) + realmin);
        end

        logAlpha = -inf(size(X,1),3);
        logAlpha(1,1) = log(model.pi0(1)) + logB(1,1);

        for t = 2:size(X,1)

            for s = 1:3

                previous = logAlpha(t-1,:) + ...
                    log(model.A(:,s)');

                m = max(previous);

                if isfinite(m)
                    logAlpha(t,s) = m + ...
                        log(sum(exp(previous-m))) + logB(t,s);
                end

            end
        end

        scores(i,k) = logAlpha(end,3);

    end

    [~,bestClass] = max(scores(i,:));

    predictedLabels{i} = classNames{bestClass};

    if mod(i,50)==0
        fprintf('Processed %d of %d test files\n',i,numTest);
    end

end

trueLabels = testLabels(:);

[~,trueIdx] = ismember(trueLabels,classNames);
[~,predIdx] = ismember(predictedLabels,classNames);

C = confusionmat(trueIdx,predIdx,'Order',1:numClasses);

accuracy = sum(diag(C))/sum(C(:))*100;

fprintf('\nConfusion Matrix:\n');
disp(C);

fprintf('Overall Accuracy: %.2f %%\n',accuracy);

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

    f1Score(k) = ...
        2*precision(k)*sensitivity(k)/ ...
        (precision(k)+sensitivity(k)+eps);

end

Results.ClassNames = classNames;
Results.ConfusionMatrix = C;
Results.Accuracy = accuracy;
Results.Precision = precision*100;
Results.Sensitivity = sensitivity*100;
Results.Specificity = specificity*100;
Results.F1Score = f1Score*100;
Results.PredictedLabels = predictedLabels;
Results.TrueLabels = trueLabels;

save(fullfile(outputFolder,'GMM_HMM_Results_12Class.mat'), ...
    'Results','scores','-v7.3');

figure;
confusionchart(C,classNames);
title('12-Class GMM-HMM Confusion Matrix');

saveas(gcf,fullfile(outputFolder, ...
    'GMM_HMM_Confusion_Matrix_12Class.png'));

fprintf('\nEvaluation completed successfully!\n');