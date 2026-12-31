clc;
clear;

projectPath = 'C:\Users\zahra\Documents\Persian_Speech_Recognition_GMM_HMM';

featurePath = fullfile(projectPath, ...
    'MFCC_Features','MFCC_12Class','All_MFCC_12Class.mat');

load(featurePath,'allFeatures','classNames');

fprintf('MFCC QUALITY CHECK\n');
fprintf('==================\n');

for k = 1:numel(classNames)

    classFeatures = allFeatures{k};

    totalFrames = 0;
    featureDimensions = [];
    invalidFiles = 0;

    for i = 1:numel(classFeatures)

        X = classFeatures{i};

        totalFrames = totalFrames + size(X,1);
        featureDimensions(end+1) = size(X,2);

        if isempty(X) || any(~isfinite(X(:)))
            invalidFiles = invalidFiles + 1;
        end
    end

    fprintf('\nClass: %s\n',classNames{k});
    fprintf('Files: %d\n',numel(classFeatures));
    fprintf('Total Frames: %d\n',totalFrames);
    fprintf('Feature Dimensions: %d\n', ...
        mode(featureDimensions));
    fprintf('Invalid Files: %d\n',invalidFiles);

end

fprintf('\nMFCC Quality Check Completed!\n');