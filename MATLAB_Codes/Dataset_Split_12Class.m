clc;
clear;

projectPath = 'C:\Users\zahra\Documents\Persian_Speech_Recognition_GMM_HMM';

featurePath = fullfile(projectPath, ...
    'MFCC_Features','MFCC_12Class','All_MFCC_12Class.mat');

outputFolder = fullfile(projectPath,'Results','12Class');

if ~exist(outputFolder,'dir')
    mkdir(outputFolder);
end

load(featurePath,'allFeatures','classNames');

rng(42);

trainFeatures = {};
testFeatures = {};

trainLabels = {};
testLabels = {};

trainFileNames = {};
testFileNames = {};

fprintf('12-CLASS DATASET SPLITTING\n');
fprintf('=========================\n');

for k = 1:numel(classNames)

    features = allFeatures{k};
    n = numel(features);

    indices = randperm(n);

    nTest = max(1,round(0.20*n));

    testIdx = indices(1:nTest);
    trainIdx = indices(nTest+1:end);

    for i = trainIdx
        trainFeatures{end+1,1} = features{i};
        trainLabels{end+1,1} = classNames{k};
        trainFileNames{end+1,1} = sprintf('%s_sample_%d',classNames{k},i);
    end

    for i = testIdx
        testFeatures{end+1,1} = features{i};
        testLabels{end+1,1} = classNames{k};
        testFileNames{end+1,1} = sprintf('%s_sample_%d',classNames{k},i);
    end

    fprintf('%s: Train = %d | Test = %d\n', ...
        classNames{k},numel(trainIdx),numel(testIdx));

end

save(fullfile(outputFolder,'Dataset_Split_12Class.mat'), ...
    'trainFeatures','testFeatures', ...
    'trainLabels','testLabels', ...
    'trainFileNames','testFileNames', ...
    'classNames','-v7.3');

fprintf('\nDataset splitting completed successfully!\n');
fprintf('Total training files: %d\n',numel(trainFeatures));
fprintf('Total testing files: %d\n',numel(testFeatures));