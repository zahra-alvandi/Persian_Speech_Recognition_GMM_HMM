clc;
clear;

projectPath = 'C:\Users\zahra\Documents\Persian_Speech_Recognition_GMM_HMM';

classNames = {'0','1','2','3','4','5','6','7','8','9','Salam','Khodahafez'};

outputPath = fullfile(projectPath,'Preprocessing','Audio_12Class');

if ~exist(outputPath,'dir')
    mkdir(outputPath);
end

for k = 1:numel(classNames)

    className = classNames{k};

    inputFolder = fullfile(projectPath,'Dataset',className);
    outputFolder = fullfile(outputPath,className);

    if ~exist(outputFolder,'dir')
        mkdir(outputFolder);
    end

    files = dir(fullfile(inputFolder,'*.wav'));

    for i = 1:numel(files)

        inputFile = fullfile(inputFolder,files(i).name);

        [audio,fs] = audioread(inputFile);

        if size(audio,2) > 1
            audio = mean(audio,2);
        end

        if fs ~= 16000
            audio = resample(audio,16000,fs);
        end

        audio = audio ./ (max(abs(audio)) + eps);

        outputFile = fullfile(outputFolder,files(i).name);

        audiowrite(outputFile,audio,16000);
    end

    fprintf('%s completed: %d files\n',className,numel(files));

end

fprintf('\n12-Class Audio Preprocessing Completed!\n');