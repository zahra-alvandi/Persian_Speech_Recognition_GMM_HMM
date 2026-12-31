clc;
clear;
close all;

projectPath = pwd;

load(fullfile(projectPath,'MFCC_Features', ...
    'Neural_Network_Data.mat'));

% Select one test recording from each class
testIndices = [1 6];

trainIndices = setdiff(1:size(X,1),testIndices);

XTrain = X(trainIndices,:);
YTrain = Y(trainIndices);

XTest = X(testIndices,:);
YTest = Y(testIndices);

% Save the split data
save(fullfile(projectPath,'MFCC_Features', ...
    'Neural_Network_Split.mat'), ...
    'XTrain','YTrain','XTest','YTest', ...
    'trainIndices','testIndices','classNames');

fprintf('Training samples: %d\n',size(XTrain,1));
fprintf('Testing samples: %d\n',size(XTest,1));

disp('Training labels:');
disp(YTrain');

disp('Testing labels:');
disp(YTest');

disp('Data splitting completed successfully.');