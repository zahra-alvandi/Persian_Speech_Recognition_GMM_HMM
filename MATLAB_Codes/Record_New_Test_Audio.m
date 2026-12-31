
clc;
clear;
close all;

projectPath = 'C:\Users\zahra\Documents\Persian_Speech_Recognition_GMM_HMM';

saveFolder = fullfile(projectPath,'Raw_Audio','New_Test');

if ~exist(saveFolder,'dir')
    mkdir(saveFolder);
end

fs = 16000;
recorder = audiorecorder(fs,16,1);

%% Record Salam

disp('================================');
disp('Prepare to say: SALAM');
disp('Recording starts in 3 seconds...');
pause(3);

recordblocking(recorder,3);

salamAudio = getaudiodata(recorder);

audiowrite(fullfile(saveFolder,'New_Salam.wav'), ...
    salamAudio,fs);

disp('Salam recording saved.');

%% Record Khodahafez

disp('================================');
disp('Prepare to say: KHODAHAFEZ');
disp('Recording starts in 3 seconds...');
pause(3);

recordblocking(recorder,3);

khodahafezAudio = getaudiodata(recorder);

audiowrite(fullfile(saveFolder,'New_Khodahafez.wav'), ...
    khodahafezAudio,fs);

disp('Khodahafez recording saved.');

disp('================================');
disp('Both new recordings saved successfully.');
