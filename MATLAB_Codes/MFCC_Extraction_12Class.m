clc;
clear;

projectPath = 'C:\Users\zahra\Documents\Persian_Speech_Recognition_GMM_HMM';

classNames = {'0','1','2','3','4','5','6','7','8','9','Salam','Khodahafez'};

inputPath = fullfile(projectPath,'Preprocessing','Audio_12Class');
outputPath = fullfile(projectPath,'MFCC_Features','MFCC_12Class');

if ~exist(outputPath,'dir')
    mkdir(outputPath);
end

numCoeffs = 13;
allFeatures = cell(numel(classNames),1);

for k = 1:numel(classNames)

    className = classNames{k};
    folderPath = fullfile(inputPath,className);

    files = dir(fullfile(folderPath,'*.wav'));

    classFeatures = cell(numel(files),1);

    for i = 1:numel(files)

        filePath = fullfile(folderPath,files(i).name);

        [audio,fs] = audioread(filePath);

        mfccData = mfcc(audio,fs,'NumCoeffs',numCoeffs);

        classFeatures{i} = mfccData;

    end

    allFeatures{k} = classFeatures;

    save(fullfile(outputPath,[className '_MFCC.mat']), ...
        'classFeatures','className','numCoeffs');

    fprintf('%s: %d files processed\n',className,numel(files));

end

save(fullfile(outputPath,'All_MFCC_12Class.mat'), ...
    'allFeatures','classNames','numCoeffs','-v7.3');

fprintf('\n12-Class MFCC Extraction Completed!\n');