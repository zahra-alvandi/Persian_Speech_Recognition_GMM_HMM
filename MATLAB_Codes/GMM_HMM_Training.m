
clc;
clear;
close all;

projectPath = 'C:\Users\zahra\Documents\Persian_Speech_Recognition_GMM_HMM';

load(fullfile(projectPath,'HMM_Model', ...
    'HMM_CrossValidation_Data.mat'));

classes = {'Salam','Khodahafez'};

numStates = 3;
numMixtures = 2;
numFolds = 5;

% Left-to-right HMM transition matrix
A = [0.7 0.3 0;
     0   0.7 0.3;
     0   0   1];

% Initial state probabilities
pi0 = [1 0 0];

Results = struct();
ConfusionMatrix = zeros(2,2);

for fold = 1:numFolds

    fprintf('\n========== FOLD %d ==========\n',fold);

    Models = cell(1,2);

    % Train one GMM-HMM for each word
    for c = 1:2

        className = classes{c};
        trainSequences = CVData.(className)(fold).Train;

        Models{c}.A = A;
        Models{c}.pi = pi0;

        fprintf('\nTraining model: %s\n',className);

        for s = 1:numStates

            stateFeatures = [];

            for k = 1:numel(trainSequences)

                X = trainSequences{k};
                T = size(X,1);

                boundaries = round(linspace(0,T,numStates+1));

                firstFrame = boundaries(s)+1;
                lastFrame = boundaries(s+1);

                if firstFrame <= lastFrame
                    stateFeatures = [stateFeatures; ...
                        X(firstFrame:lastFrame,:)];
                end

            end

            options = statset('MaxIter',300);

            Models{c}.GMM{s} = fitgmdist( ...
                stateFeatures,numMixtures, ...
                'CovarianceType','diagonal', ...
                'RegularizationValue',1e-4, ...
                'Replicates',3, ...
                'Options',options);

            fprintf('State %d trained | Frames: %d\n', ...
                s,size(stateFeatures,1));

        end
    end

    % Test one sample from each class
    for trueClass = 1:2

        testSequence = CVData.(classes{trueClass})(fold).Test{1};

        scores = zeros(1,2);

        for c = 1:2
            scores(c) = calculateGMMHMMScore( ...
                testSequence,Models{c});
        end

        [~,predictedClass] = max(scores);

        ConfusionMatrix(trueClass,predictedClass) = ...
            ConfusionMatrix(trueClass,predictedClass)+1;

        Results(fold).TrueClass{trueClass} = ...
            classes{trueClass};

        Results(fold).PredictedClass{trueClass} = ...
            classes{predictedClass};

        fprintf('Actual: %s | Predicted: %s\n', ...
            classes{trueClass},classes{predictedClass});

    end
end

accuracy = sum(diag(ConfusionMatrix)) / ...
    sum(ConfusionMatrix(:)) * 100;

fprintf('\n========== FINAL RESULTS ==========\n');

disp('Confusion Matrix:');
disp(ConfusionMatrix);

fprintf('Accuracy: %.2f %%\n',accuracy);

outputFolder = fullfile(projectPath,'Results');

if ~exist(outputFolder,'dir')
    mkdir(outputFolder);
end

save(fullfile(outputFolder,'GMM_HMM_Results.mat'), ...
    'Results','ConfusionMatrix','accuracy', ...
    'numStates','numMixtures','A','pi0');

disp('GMM-HMM training and evaluation completed.');

% ------------------------------------------------
% Local function: GMM-HMM forward scoring
% ------------------------------------------------

function totalScore = calculateGMMHMMScore(X,Model)

    T = size(X,1);
    S = numel(Model.GMM);

    logEmission = zeros(T,S);

    for s = 1:S

        probabilities = pdf(Model.GMM{s},X);
        probabilities = max(probabilities,realmin);

        logEmission(:,s) = log(probabilities);

    end

    logA = log(max(Model.A,realmin));
    logPi = log(max(Model.pi,realmin));

    alpha = -inf(T,S);

    alpha(1,:) = logPi + logEmission(1,:);

    for t = 2:T

        for s = 1:S

            previous = alpha(t-1,:) + logA(:,s)';

            alpha(t,s) = logEmission(t,s) + ...
                logSumExpValue(previous);

        end
    end

    totalScore = logSumExpValue(alpha(T,:));

end

% ------------------------------------------------
% Stable log-sum-exp function
% ------------------------------------------------

function result = logSumExpValue(values)

    maximum = max(values);

    if isinf(maximum)
        result = maximum;
    else
        result = maximum + log(sum(exp(values-maximum)));
    end

end
