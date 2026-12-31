clc;
clear;
close all;

projectPath = 'C:\Users\zahra\Documents\Persian_Speech_Recognition_GMM_HMM';

load(fullfile(projectPath,'MFCC_Features','MFCC_Features.mat'));

classes = {'Salam','Khodahafez'};

HMMData = struct();

for c = 1:numel(classes)

    className = classes{c};
    data = features.(className);

    HMMData.(className) = cell(1,numel(data));

    for k = 1:numel(data)

        HMMData.(className){k} = data(k).MFCC;

        fprintf('%s | Sample %d | Frames: %d | Features: %d\n', ...
            className,k, ...
            size(data(k).MFCC,1), ...
            size(data(k).MFCC,2));

    end
end

outputFolder = fullfile(projectPath,'HMM_Model');

if ~exist(outputFolder,'dir')
    mkdir(outputFolder);
end

save(fullfile(outputFolder,'HMM_Training_Data.mat'),'HMMData');

disp('HMM data preparation completed successfully.');