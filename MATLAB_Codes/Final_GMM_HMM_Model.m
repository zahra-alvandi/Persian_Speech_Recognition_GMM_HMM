
clc;
clear;
close all;

projectPath = 'C:\Users\zahra\Documents\Persian_Speech_Recognition_GMM_HMM';

load(fullfile(projectPath,'HMM_Model', ...
    'HMM_Training_Data.mat'));

classes = {'Salam','Khodahafez'};

numStates = 3;
numMixtures = 2;

A = [0.7 0.3 0;
     0   0.7 0.3;
     0   0   1];

pi0 = [1 0 0];

FinalModels = struct();

for c = 1:numel(classes)

    className = classes{c};
    samples = HMMData.(className);

    fprintf('\nTraining final model: %s\n',className);

    FinalModels.(className).A = A;
    FinalModels.(className).pi = pi0;

    for s = 1:numStates

        stateFeatures = [];

        for k = 1:numel(samples)

            X = samples{k};
            T = size(X,1);

            boundaries = round(linspace(0,T,numStates+1));

            firstFrame = boundaries(s)+1;
            lastFrame = boundaries(s+1);

            stateFeatures = [stateFeatures; ...
                X(firstFrame:lastFrame,:)];

        end

        options = statset('MaxIter',300);

        FinalModels.(className).GMM{s} = fitgmdist( ...
            stateFeatures,numMixtures, ...
            'CovarianceType','diagonal', ...
            'RegularizationValue',1e-4, ...
            'Replicates',3, ...
            'Options',options);

        fprintf('State %d trained | Frames: %d\n', ...
            s,size(stateFeatures,1));

    end
end

FinalModelInfo.NumStates = numStates;
FinalModelInfo.NumMixtures = numMixtures;
FinalModelInfo.Classes = classes;
FinalModelInfo.SamplingRate = 16000;
FinalModelInfo.NumMFCC = 14;

outputFolder = fullfile(projectPath,'GMM_HMM_Recognition');

if ~exist(outputFolder,'dir')
    mkdir(outputFolder);
end

save(fullfile(outputFolder,'Final_GMM_HMM_Models.mat'), ...
    'FinalModels','FinalModelInfo');

disp('Final GMM-HMM models saved successfully.');
