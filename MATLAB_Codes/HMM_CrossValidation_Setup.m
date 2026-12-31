clc;
clear;
close all;

projectPath = 'C:\Users\zahra\Documents\Persian_Speech_Recognition_GMM_HMM';

load(fullfile(projectPath,'HMM_Model','HMM_Training_Data.mat'));

classes = {'Salam','Khodahafez'};
numFolds = 5;

CVData = struct();

for c = 1:numel(classes)

    className = classes{c};
    samples = HMMData.(className);

    if numel(samples) ~= 5
        error('Expected exactly 5 samples for %s.',className);
    end

    for fold = 1:numFolds

        testIndex = fold;
        trainIndices = setdiff(1:5,testIndex);

        CVData.(className)(fold).Train = samples(trainIndices);
        CVData.(className)(fold).Test = samples(testIndex);

        fprintf('%s | Fold %d | Train: %d | Test: 1\n', ...
            className,fold,numel(trainIndices));

    end
end

save(fullfile(projectPath,'HMM_Model', ...
    'HMM_CrossValidation_Data.mat'),'CVData');

disp('Cross-validation data prepared successfully.');