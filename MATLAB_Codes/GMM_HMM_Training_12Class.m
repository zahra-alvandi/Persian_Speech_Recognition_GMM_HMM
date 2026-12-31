clc;
clear;

projectPath = 'C:\Users\zahra\Documents\Persian_Speech_Recognition_GMM_HMM';

dataPath = fullfile(projectPath,'Results','12Class', ...
    'Dataset_Split_12Class.mat');

outputPath = fullfile(projectPath,'GMM_Model','GMM_HMM_12Class');

if ~exist(outputPath,'dir')
    mkdir(outputPath);
end

load(dataPath,'trainFeatures','trainLabels','classNames');

rng(42);

numStates = 3;
numMixtures = 2;
numCoeffs = 14;

A = [0.7 0.3 0;
     0   0.7 0.3;
     0   0   1];

pi0 = [1 0 0];

options = statset('MaxIter',500,'Display','off');

FinalModels = cell(numel(classNames),1);

fprintf('GMM-HMM TRAINING - 12 CLASSES\n');
fprintf('=============================\n');

for k = 1:numel(classNames)

    className = classNames{k};

    idx = strcmp(trainLabels,className);

    classData = trainFeatures(idx);

    fprintf('\nTraining class: %s\n',className);
    fprintf('Training samples: %d\n',numel(classData));

    stateData = cell(numStates,1);

    for s = 1:numStates
        stateData{s} = [];
    end

    for i = 1:numel(classData)

        X = classData{i};

        if size(X,2) ~= numCoeffs || isempty(X)
            error('Invalid MFCC dimensions in class %s.',className);
        end

        T = size(X,1);

        boundaries = round(linspace(0,T,numStates+1));

        for s = 1:numStates

            startFrame = boundaries(s)+1;
            endFrame = boundaries(s+1);

            if startFrame <= endFrame
                stateData{s} = [stateData{s}; ...
                    X(startFrame:endFrame,:)];
            end

        end
    end

    model.ClassName = className;
    model.A = A;
    model.pi0 = pi0;

    for s = 1:numStates

        fprintf('  Training state %d ...\n',s);

        Xstate = stateData{s};

        if size(Xstate,1) < numMixtures
            error('Not enough frames for GMM training.');
        end

        model.States(s).GMM = fitgmdist( ...
            Xstate,numMixtures, ...
            'CovarianceType','diagonal', ...
            'RegularizationValue',1e-5, ...
            'Replicates',2, ...
            'Options',options);

        fprintf('  State %d completed.\n',s);

    end

    FinalModels{k} = model;

    fprintf('Class %s completed successfully.\n',className);

end

ModelInfo.NumClasses = numel(classNames);
ModelInfo.NumStates = numStates;
ModelInfo.NumMixtures = numMixtures;
ModelInfo.NumCoefficients = numCoeffs;
ModelInfo.TransitionMatrix = A;
ModelInfo.InitialProbabilities = pi0;

save(fullfile(outputPath,'Final_GMM_HMM_Models_12Class.mat'), ...
    'FinalModels','ModelInfo','classNames','-v7.3');

fprintf('\n====================================\n');
fprintf('12-CLASS GMM-HMM TRAINING COMPLETED!\n');
fprintf('====================================\n');