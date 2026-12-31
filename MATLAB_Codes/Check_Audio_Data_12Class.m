clc;
clear;

projectPath = 'C:\Users\zahra\Documents\Persian_Speech_Recognition_GMM_HMM';

classNames = {'0','1','2','3','4','5','6','7','8','9','Salam','Khodahafez'};

fprintf('AUDIO DATASET INSPECTION\n');
fprintf('========================\n');

for k = 1:numel(classNames)

    folderPath = fullfile(projectPath,'Dataset',classNames{k});
    files = dir(fullfile(folderPath,'*.wav'));

    if ~isempty(files)
        filePath = fullfile(folderPath,files(1).name);
        info = audioinfo(filePath);

        fprintf('\nClass: %s\n',classNames{k});
        fprintf('Sample Rate: %d Hz\n',info.SampleRate);
        fprintf('Channels: %d\n',info.NumChannels);
        fprintf('Duration: %.2f seconds\n',info.Duration);
    end
end