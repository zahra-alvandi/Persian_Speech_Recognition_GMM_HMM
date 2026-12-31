
clc;
clear;
close all;

projectPath = 'C:\Users\zahra\Documents\Persian_Speech_Recognition_GMM_HMM';

resultsFolder = fullfile(projectPath,'Results','12Class');

% Load the three model results
gmmData = load(fullfile(resultsFolder, ...
    'GMM_HMM_Results_12Class.mat'),'Results');

mlpData = load(fullfile(resultsFolder, ...
    'MLP_Results_12Class.mat'),'Results');

deepData = load(fullfile(resultsFolder, ...
    'Deep_MLP_Results_12Class.mat'),'Results');

GMM = gmmData.Results;
MLP = mlpData.Results;
DeepMLP = deepData.Results;

% Create comparison table
Model = ["GMM-HMM"; "MLP"; "Deep MLP"];

Accuracy = [
    GMM.Accuracy;
    MLP.Accuracy;
    DeepMLP.Accuracy
];

Precision = [
    mean(GMM.Precision);
    mean(MLP.Precision);
    mean(DeepMLP.Precision)
];

Sensitivity = [
    mean(GMM.Sensitivity);
    mean(MLP.Sensitivity);
    mean(DeepMLP.Sensitivity)
];

Specificity = [
    mean(GMM.Specificity);
    mean(MLP.Specificity);
    mean(DeepMLP.Specificity)
];

F1Score = [
    mean(GMM.F1Score);
    mean(MLP.F1Score);
    mean(DeepMLP.F1Score)
];

ComparisonTable = table(Model,Accuracy,Precision, ...
    Sensitivity,Specificity,F1Score);

fprintf('\nFINAL MODEL COMPARISON - 12 CLASSES\n');
fprintf('====================================\n');
disp(ComparisonTable);

% Save Excel file
excelPath = fullfile(resultsFolder, ...
    'Final_Model_Comparison_12Class.xlsx');

writetable(ComparisonTable,excelPath);

% Save comparison chart
figure;

bar(Accuracy);

set(gca,'XTickLabel',Model);
ylabel('Accuracy (%)');
xlabel('Model');
title('Accuracy Comparison of Three Models');
ylim([0 100]);
grid on;

chartPath = fullfile(resultsFolder, ...
    'Final_Model_Accuracy_Comparison_12Class.png');

saveas(gcf,chartPath);

% Save MATLAB results
save(fullfile(resultsFolder, ...
    'Final_Model_Comparison_12Class.mat'), ...
    'ComparisonTable');

fprintf('\nComparison files saved successfully!\n');
fprintf('Excel: %s\n',excelPath);
fprintf('Chart: %s\n',chartPath);
