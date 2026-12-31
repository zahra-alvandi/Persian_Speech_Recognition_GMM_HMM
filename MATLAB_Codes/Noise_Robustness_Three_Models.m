
clc;
clear;
close all;

projectPath = 'C:\Users\zahra\Documents\Persian_Speech_Recognition_GMM_HMM';
outputFolder = fullfile(projectPath,'Results');

fprintf('========================================\n');
fprintf('THREE MODEL NOISE ROBUSTNESS EVALUATION\n');
fprintf('========================================\n');

%% Load data
load(fullfile(projectPath,'Preprocessing','Preprocessed_Audio.mat'));
load(fullfile(projectPath,'MFCC_Features','Neural_Network_Data.mat'));
load(fullfile(projectPath,'HMM_Model','HMM_CrossValidation_Data.mat'));

classes = {'Salam','Khodahafez'};

numFolds = 5;
numStates = 3;
numMixtures = 2;

snrLevels = [Inf 20 10 5];
conditionNames = {'Clean','SNR_20dB','SNR_10dB','SNR_5dB'};

A = [0.7 0.3 0;
     0   0.7 0.3;
     0   0   1];

pi0 = [1 0 0];

allResults = struct();

%% Evaluate each noise condition

for condition = 1:numel(snrLevels)

    fprintf('\n========================================\n');
    fprintf('Condition: %s\n',conditionNames{condition});
    fprintf('========================================\n');

    trueLabels = [];
    predictionsGMM = [];
    predictionsMLP = [];
    predictionsDeep = [];
    measuredSNR = [];

    for fold = 1:numFolds

        fprintf('\n---------- Fold %d ----------\n',fold);

        testIdx = [fold fold+5];
        trainIdx = setdiff(1:10,testIdx);

        %% 1. Train GMM-HMM

        Models = cell(1,2);

        for c = 1:2

            className = classes{c};
            trainSequences = CVData.(className)(fold).Train;

            Models{c}.A = A;
            Models{c}.pi = pi0;

            for s = 1:numStates

                stateFeatures = [];

                for k = 1:numel(trainSequences)

                    sequence = trainSequences{k};
                    T = size(sequence,1);

                    boundaries = round(linspace(0,T,numStates+1));

                    firstFrame = boundaries(s)+1;
                    lastFrame = boundaries(s+1);

                    if firstFrame <= lastFrame
                        stateFeatures = [stateFeatures; ...
                            sequence(firstFrame:lastFrame,:)];
                    end
                end

                rng(100+fold);

                options = statset('MaxIter',300);

                Models{c}.GMM{s} = fitgmdist( ...
                    stateFeatures,numMixtures, ...
                    'CovarianceType','diagonal', ...
                    'RegularizationValue',1e-4, ...
                    'Replicates',3, ...
                    'Options',options);
            end
        end

        %% 2. Train MLP and Deep Neural Network

        XTrain = X(trainIdx,:);
        YTrain = Y(trainIdx);

        mu = mean(XTrain,1);
        sigma = std(XTrain,0,1);
        sigma(sigma == 0) = 1;

        XTrainNorm = (XTrain-mu)./sigma;

        TTrain = zeros(2,numel(YTrain));

        for i = 1:numel(YTrain)
            TTrain(YTrain(i),i) = 1;
        end

        % MLP
        rng(1);

        netMLP = patternnet(3,'trainscg');
        netMLP.divideFcn = 'dividetrain';
        netMLP.trainParam.epochs = 300;
        netMLP.trainParam.showWindow = false;

        netMLP = train(netMLP,XTrainNorm',TTrain);

        % Deep Neural Network
        rng(200+fold);

        netDeep = patternnet([16 8],'trainscg');
        netDeep.divideFcn = 'dividetrain';
        netDeep.trainParam.epochs = 300;
        netDeep.trainParam.showWindow = false;

        netDeep = train(netDeep,XTrainNorm',TTrain);

        %% 3. Test clean or noisy audio

        for trueClass = 1:2

            className = classes{trueClass};

            x = PreprocessedData.(className)(fold).Signal;
            x = x(:);

            if isfinite(snrLevels(condition))

                signalPower = mean(x.^2);
                noisePower = signalPower / ...
                    (10^(snrLevels(condition)/10));

                rng(1000 + fold*10 + trueClass);

                noise = sqrt(noisePower)*randn(size(x));
                testSignal = x + noise;

                actualSNR = 10*log10( ...
                    mean(x.^2)/mean(noise.^2));

            else

                testSignal = x;
                actualSNR = Inf;

            end

            measuredSNR = [measuredSNR; actualSNR];

            % Extract MFCC
            testMFCC = mfcc(testSignal,16000, ...
                'NumCoeffs',13);

            %% GMM-HMM prediction

            scores = zeros(1,2);

            for c = 1:2
                scores(c) = calculateGMMHMMScore( ...
                    testMFCC,Models{c});
            end

            [~,predGMM] = max(scores);

            predictionsGMM = [predictionsGMM; predGMM];

            %% MLP and Deep NN prediction

            meanFeatures = mean(testMFCC,1);
            stdFeatures = std(testMFCC,0,1);

            testVector = [meanFeatures stdFeatures];

            testVectorNorm = (testVector-mu)./sigma;

            outputMLP = netMLP(testVectorNorm');
            [~,predMLP] = max(outputMLP);

            outputDeep = netDeep(testVectorNorm');
            [~,predDeep] = max(outputDeep);

            predictionsMLP = [predictionsMLP; predMLP];
            predictionsDeep = [predictionsDeep; predDeep];

            trueLabels = [trueLabels; trueClass];

            fprintf('%s | GMM-HMM: %s | MLP: %s | Deep NN: %s\n', ...
                className,classes{predGMM}, ...
                classes{predMLP},classes{predDeep});

        end
    end

    %% 4. Calculate confusion matrices and metrics

    C_GMM = confusionmat(trueLabels,predictionsGMM,'Order',[1 2]);
    C_MLP = confusionmat(trueLabels,predictionsMLP,'Order',[1 2]);
    C_Deep = confusionmat(trueLabels,predictionsDeep,'Order',[1 2]);

    metricsGMM = calculateMetrics(C_GMM);
    metricsMLP = calculateMetrics(C_MLP);
    metricsDeep = calculateMetrics(C_Deep);

    allResults(condition).Condition = conditionNames{condition};
    allResults(condition).SNR = snrLevels(condition);
    allResults(condition).MeasuredSNR = measuredSNR;

    allResults(condition).GMM_HMM.ConfusionMatrix = C_GMM;
    allResults(condition).GMM_HMM.Metrics = metricsGMM;
    allResults(condition).GMM_HMM.Predictions = predictionsGMM;

    allResults(condition).MLP.ConfusionMatrix = C_MLP;
    allResults(condition).MLP.Metrics = metricsMLP;
    allResults(condition).MLP.Predictions = predictionsMLP;

    allResults(condition).DeepNN.ConfusionMatrix = C_Deep;
    allResults(condition).DeepNN.Metrics = metricsDeep;
    allResults(condition).DeepNN.Predictions = predictionsDeep;

    fprintf('\nGMM-HMM Accuracy: %.2f%%\n',metricsGMM.Accuracy);
    fprintf('MLP Accuracy: %.2f%%\n',metricsMLP.Accuracy);
    fprintf('Deep NN Accuracy: %.2f%%\n',metricsDeep.Accuracy);

end

%% 5. Create comparison table

Method = strings(12,1);
Condition = strings(12,1);

Accuracy = zeros(12,1);
Sensitivity = zeros(12,1);
Specificity = zeros(12,1);
Precision = zeros(12,1);
F1Score = zeros(12,1);

row = 0;

for condition = 1:numel(snrLevels)

    for method = 1:3

        row = row+1;

        if method == 1
            result = allResults(condition).GMM_HMM.Metrics;
            Method(row) = "GMM-HMM";

        elseif method == 2
            result = allResults(condition).MLP.Metrics;
            Method(row) = "MLP Neural Network";

        else
            result = allResults(condition).DeepNN.Metrics;
            Method(row) = "Deep Neural Network";
        end

        Condition(row) = conditionNames{condition};

        Accuracy(row) = result.Accuracy;
        Sensitivity(row) = result.Sensitivity;
        Specificity(row) = result.Specificity;
        Precision(row) = result.Precision;
        F1Score(row) = result.F1Score;

    end
end

ComparisonTable = table(Method,Condition,Accuracy, ...
    Sensitivity,Specificity,Precision,F1Score);

fprintf('\n========================================\n');
fprintf('THREE MODEL NOISE ROBUSTNESS COMPARISON\n');
fprintf('========================================\n');

disp(ComparisonTable);

%% 6. Save results in separate files

save(fullfile(outputFolder, ...
    'Noise_Robustness_Three_Models_Results.mat'), ...
    'allResults','ComparisonTable','snrLevels','conditionNames');

writetable(ComparisonTable, ...
    fullfile(outputFolder, ...
    'Noise_Robustness_Three_Models.xlsx'));

fprintf('\nThree-model noise robustness evaluation completed.\n');
fprintf('New results saved successfully.\n');

%% Local function: GMM-HMM forward scoring

function totalScore = calculateGMMHMMScore(X,Model)

    T = size(X,1);
    S = numel(Model.GMM);

    logEmission = zeros(T,S);

    for s = 1:S

        probabilities = pdf(Model.GMM{s},X);
        probabilities = max(probabilities,realmin);

        logEmission(:,s) = log(probabilities);

    end

    logA = log(Model.A);
    logPi = log(Model.pi);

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

%% Stable log-sum-exp

function result = logSumExpValue(values)

    maximum = max(values);

    if isinf(maximum)
        result = maximum;
    else
        result = maximum + log(sum(exp(values-maximum)));
    end

end

%% Performance metrics

function metrics = calculateMetrics(C)

    TP = C(1,1);
    FN = C(1,2);
    FP = C(2,1);
    TN = C(2,2);

    metrics.Accuracy = ...
        (TP+TN)/sum(C(:))*100;

    metrics.Sensitivity = ...
        TP/(TP+FN+eps)*100;

    metrics.Specificity = ...
        TN/(TN+FP+eps)*100;

    metrics.Precision = ...
        TP/(TP+FP+eps)*100;

    precision = metrics.Precision/100;
    recall = metrics.Sensitivity/100;

    metrics.F1Score = ...
        2*precision*recall/(precision+recall+eps)*100;

end
