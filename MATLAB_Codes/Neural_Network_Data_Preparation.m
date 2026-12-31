clc;
clear;
close all;

projectPath = pwd;

load(fullfile(projectPath,'MFCC_Features', ...
    'MFCC_Features.mat'));

classNames = {'Salam','Khodahafez'};

X = [];
Y = [];
fileLabels = [];

for c = 1:numel(classNames)

    className = classNames{c};
    data = features.(className);

    for i = 1:numel(data)

        mfccData = data(i).MFCC;

        % Mean and standard deviation of each MFCC coefficient
        meanFeatures = mean(mfccData,1);
        stdFeatures = std(mfccData,0,1);

        % Create one feature vector per audio file
        featureVector = [meanFeatures stdFeatures];

        X = [X; featureVector];

        Y = [Y; c];

        fileLabels = [fileLabels; ...
            string(data(i).FileName)];

    end
end

save(fullfile(projectPath,'MFCC_Features', ...
    'Neural_Network_Data.mat'), ...
    'X','Y','fileLabels','classNames');

disp('Neural network data preparation completed.');

fprintf('Number of audio samples: %d\n',size(X,1));
fprintf('Number of input features: %d\n',size(X,2));

disp('Class labels:');
disp(Y);