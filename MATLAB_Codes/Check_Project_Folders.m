clc;
clear;
close all;

%% Persian Speech Recognition Project
% Words: Salam and Khodahafez
% Method: MFCC + GMM-HMM

disp('====================================');
disp(' Persian Speech Recognition Project ');
disp('====================================');

%% Check project folders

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

fprintf('\nChecking project folders...\n\n');

for i = 1:length(folders)

    if isfolder(folders{i})
        fprintf('[OK] %s\n', folders{i});
    else
        fprintf('[MISSING] %s\n', folders{i});
    end

end

%% Check dataset subfolders

disp(' ');
disp('Checking word folders...');

if isfolder(fullfile('Dataset','Salam'))
    disp('[OK] Salam folder');
else
    disp('[MISSING] Salam folder');
end

if isfolder(fullfile('Dataset','Khodahafez'))
    disp('[OK] Khodahafez folder');
else
    disp('[MISSING] Khodahafez folder');
end

disp(' ');
disp('Folder checking completed.');