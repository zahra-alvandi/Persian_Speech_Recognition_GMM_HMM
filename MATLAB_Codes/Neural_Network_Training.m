clc;
clear;
close all;

projectPath = pwd;

load(fullfile(projectPath,'MFCC_Features', ...
    'Neural_Network_Split.mat'));

% Normalize features using training data only
mu = mean(XTrain,1);
sigma = std(XTrain,0,1);
sigma(sigma == 0) = 1;

XTrainNorm = (XTrain - mu) ./ sigma;
XTestNorm = (XTest - mu) ./ sigma;

% Convert labels to one-hot targets
TTrain = zeros(2,numel(YTrain));

for i = 1:numel(YTrain)
    TTrain(YTrain(i),i) = 1;
end

% Create a feedforward neural network
rng(1);

hiddenNeurons = 3;

net = patternnet(hiddenNeurons,'trainscg');

% Use all training samples for network training
net.divideFcn = 'dividetrain';

net.trainParam.epochs = 300;
net.trainParam.showWindow = false;

% Train the network
[net,tr] = train(net,XTrainNorm',TTrain);

% Predict test samples
outputs = net(XTestNorm');

[~,predictedLabels] = max(outputs,[],1);

predictedLabels = predictedLabels';

% Display results
disp('Actual labels:');
disp(YTest');

disp('Predicted labels:');
disp(predictedLabels');

% Calculate accuracy
accuracy = mean(predictedLabels == YTest) * 100;

fprintf('Neural Network Accuracy: %.2f%%\n',accuracy);

% Save trained network and results
save(fullfile(projectPath,'Results', ...
    'Neural_Network_Initial_Results.mat'), ...
    'net','tr','mu','sigma','outputs', ...
    'YTest','predictedLabels','accuracy');

disp('Neural network training completed.');