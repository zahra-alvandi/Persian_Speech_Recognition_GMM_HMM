clc;
clear;
close all;

projectPath = 'C:\Users\zahra\Documents\Persian_Speech_Recognition_GMM_HMM';
resultsPath = fullfile(projectPath,'Results');

load(fullfile(resultsPath, ...
    'Processing_Time_Three_Models.mat'));

figure('Name','Three Model Processing Time');

bar(ProcessingResults.AverageTime_sec * 1000);

set(gca,'XTickLabel',ProcessingResults.Method);

ylabel('Average Processing Time (ms)');
xlabel('Recognition Model');

title('Processing Time Comparison of Three Models');

grid on;

saveas(gcf,fullfile(resultsPath, ...
    'Three_Model_Processing_Time.png'));

savefig(gcf,fullfile(resultsPath, ...
    'Three_Model_Processing_Time.fig'));

fprintf('Three-model processing time plots saved successfully.\n');