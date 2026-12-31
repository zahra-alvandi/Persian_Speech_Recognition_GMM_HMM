clc;
clear;
close all;

projectPath = 'C:\Users\zahra\Documents\Persian_Speech_Recognition_GMM_HMM';

load(fullfile(projectPath,'MFCC_Features','MFCC_Features.mat'));

folders = {'Salam','Khodahafez'};

GMMData = struct();

for c = 1:numel(folders)

    className = folders{c};
    data = features.(className);

    allFeatures = [];

    for k = 1:numel(data)
        allFeatures = [allFeatures; data(k).MFCC];
    end

    GMMData.(className) = allFeatures;

    fprintf('%s | Total frames: %d | Features: %d\n', ...
        className,size(allFeatures,1),size(allFeatures,2));

end

outputFolder = fullfile(projectPath,'GMM_Model');

if ~exist(outputFolder,'dir')
    mkdir(outputFolder);
end

save(fullfile(outputFolder,'GMM_Training_Data.mat'),'GMMData');

disp('GMM training data preparation completed.');