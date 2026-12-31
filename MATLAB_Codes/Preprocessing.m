clc;
clear;
close all;

projectPath = 'C:\Users\zahra\Documents\Persian_Speech_Recognition_GMM_HMM';

folders = {'Salam','Khodahafez'};

outputFolder = fullfile(projectPath,'Preprocessing');

if ~exist(outputFolder,'dir')
    mkdir(outputFolder);
end

fsTarget = 16000;

PreprocessedData = struct();

for c = 1:numel(folders)

    className = folders{c};
    inputFolder = fullfile(projectPath,'Dataset',className);

    files = dir(fullfile(inputFolder,'*.wav'));

    for k = 1:numel(files)

        filePath = fullfile(inputFolder,files(k).name);

        [x,fs] = audioread(filePath);

        % Convert stereo to mono
        if size(x,2) > 1
            x = mean(x,2);
        end

        % Resample if necessary
        if fs ~= fsTarget
            x = resample(x,fsTarget,fs);
        end

        % Remove DC component
        x = x - mean(x);

        % Normalize amplitude
        x = x / (max(abs(x)) + eps);

        PreprocessedData.(className)(k).FileName = files(k).name;
        PreprocessedData.(className)(k).Signal = x;
        PreprocessedData.(className)(k).SamplingRate = fsTarget;

        fprintf('%s | %s | %.2f sec\n', ...
            className,files(k).name,length(x)/fsTarget);

    end
end

save(fullfile(outputFolder,'Preprocessed_Audio.mat'), ...
    'PreprocessedData','fsTarget');

disp('Preprocessing completed successfully.');