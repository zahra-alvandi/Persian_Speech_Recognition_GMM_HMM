clc;
clear;
close all;

projectPath = pwd;

% Load GMM-HMM results
load(fullfile(projectPath,'Results', ...
    'Final_Performance_Metrics.mat'));

GMM_HMM = PerformanceMetrics;

% Load Neural Network results
load(fullfile(projectPath,'Results', ...
    'Neural_Network_Cross_Validation_Results.mat'));

ANN_C = C;

% Calculate ANN performance metrics
TP = ANN_C(1,1);
FN = ANN_C(1,2);
FP = ANN_C(2,1);
TN = ANN_C(2,2);

ANN_Accuracy = accuracy;
ANN_Sensitivity = TP/(TP+FN)*100;
ANN_Specificity = TN/(TN+FP)*100;
ANN_Precision = TP/(TP+FP)*100;

ANN_F1Score = ...
    2*ANN_Precision*ANN_Sensitivity / ...
    (ANN_Precision+ANN_Sensitivity);

% Create comparison table
Method = ["GMM-HMM"; "MLP Neural Network"];

Accuracy = [
    GMM_HMM.Accuracy;
    ANN_Accuracy
];

Sensitivity = [
    GMM_HMM.Sensitivity;
    ANN_Sensitivity
];

Specificity = [
    GMM_HMM.Specificity;
    ANN_Specificity
];

Precision = [
    GMM_HMM.Precision;
    ANN_Precision
];

F1Score = [
    GMM_HMM.F1Score;
    ANN_F1Score
];

ComparisonTable = table( ...
    Method,Accuracy,Sensitivity, ...
    Specificity,Precision,F1Score);

disp(ComparisonTable);

% Save comparison results
save(fullfile(projectPath,'Results', ...
    'Algorithm_Comparison_Results.mat'), ...
    'ComparisonTable');

writetable(ComparisonTable, ...
    fullfile(projectPath,'Results', ...
    'Algorithm_Comparison.xlsx'));

% Plot accuracy comparison
figure;

bar(Accuracy);

ylim([0 110]);

xticklabels(Method);
ylabel('Accuracy (%)');

title('GMM-HMM vs MLP Neural Network');

grid on;

exportgraphics(gcf, ...
    fullfile(projectPath,'Results', ...
    'Algorithm_Accuracy_Comparison.png'));

disp('Algorithm comparison completed successfully.');