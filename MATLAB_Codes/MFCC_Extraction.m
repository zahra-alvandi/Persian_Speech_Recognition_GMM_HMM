clc;
clear;
close all;

projectPath = 'C:\Users\zahra\Documents\Persian_Speech_Recognition_GMM_HMM';

load(fullfile(projectPath,'Preprocessing', ...
    'Preprocessed_Audio.mat'));

outputFolder = fullfile(projectPath,'MFCC_Features');

if ~exist(outputFolder,'dir')
    mkdir(outputFolder);
end

numCoeffs = 13;
features = struct();

folders = {'Salam','Khodahafez'};

for c = 1:numel(folders)

    className = folders{c};
    data = PreprocessedData.(className);

    for k = 1:numel(data)

        x = data(k).Signal;

        coeffs = mfcc(x,fsTarget, ...
            'NumCoeffs',numCoeffs);

        features.(className)(k).FileName = data(k).FileName;
        features.(className)(k).MFCC = coeffs;

        fprintf('%s | %s | MFCC size: %d x %d\n', ...
            className,data(k).FileName, ...
            size(coeffs,1),size(coeffs,2));

    end
end

save(fullfile(outputFolder,'MFCC_Features.mat'),'features');

disp('MFCC feature extraction completed successfully.');