clc;
clear;
close all;

projectPath = 'C:\Users\zahra\Documents\Persian_Speech_Recognition_GMM_HMM';

load(fullfile(projectPath,'GMM_Model','GMM_Training_Data.mat'));

classes = {'Salam','Khodahafez'};
numComponents = 2;

GMMModels = struct();

for c = 1:numel(classes)

    className = classes{c};
    X = GMMData.(className);

    fprintf('\nTraining GMM for %s...\n',className);

    options = statset('MaxIter',500);

    GMMModels.(className) = fitgmdist(X,numComponents, ...
        'CovarianceType','diagonal', ...
        'RegularizationValue',1e-5, ...
        'Options',options, ...
        'Replicates',5);

    fprintf('%s GMM trained successfully.\n',className);

end

save(fullfile(projectPath,'GMM_Model','Trained_GMM_Models.mat'), ...
    'GMMModels','numComponents');

disp('Both GMM models trained successfully.');