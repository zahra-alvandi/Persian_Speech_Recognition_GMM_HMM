clc;
clear;
projectPath = 'C:\Users\zahra\Documents\Persian_Speech_Recognition_GMM_HMM';

folders = {
    'Dataset'
    'Raw_Audio'
    'Preprocessing'
    'MFCC_Features'
    'GMM_Model'
    'HMM_Model'
    'GMM_HMM_Recognition'
    'Results'
    'MATLAB_Codes'
    'Report'
    'Presentation'
};

fprintf('\n========== PROJECT FOLDER AUDIT ==========\n');

for i = 1:numel(folders)
    folderPath = fullfile(projectPath, folders{i});

    if isfolder(folderPath)
        fprintf('[OK] Folder: %s\n', folders{i});
    else
        fprintf('[MISSING] Folder: %s\n', folders{i});
    end
end

fprintf('\n========== IMPORTANT FILES ==========\n');

requiredFiles = {
    'Preprocessing\Preprocessed_Audio.mat'
    'MFCC_Features\MFCC_Features.mat'
    'MFCC_Features\Neural_Network_Data.mat'
    'GMM_Model\GMM_Training_Data.mat'
    'HMM_Model\HMM_Training_Data.mat'
    'GMM_HMM_Recognition\Final_GMM_HMM_Models.mat'
    'Results\GMM_HMM_Results.mat'
    'Results\Neural_Network_Cross_Validation_Results.mat'
    'Results\Deep_Neural_Network_CV_Results.mat'
    'Results\Three_Model_Comparison.xlsx'
    'Results\Noise_Robustness_Three_Models_Results.mat'
    'Results\Processing_Time_Three_Models.mat'
    'Results\Three_Model_Processing_Time.png'
};

for i = 1:numel(requiredFiles)
    filePath = fullfile(projectPath, requiredFiles{i});

    if isfile(filePath)
        fprintf('[OK] %s\n', requiredFiles{i});
    else
        fprintf('[MISSING] %s\n', requiredFiles{i});
    end
end

fprintf('\n========== MATLAB CODE FILES ==========\n');

codeFiles = dir(fullfile(projectPath,'MATLAB_Codes','*.m'));

fprintf('Number of MATLAB scripts: %d\n',numel(codeFiles));

for i = 1:numel(codeFiles)
    fprintf('%s\n',codeFiles(i).name);
end

fprintf('\n========== AUDIT COMPLETED ==========\n');