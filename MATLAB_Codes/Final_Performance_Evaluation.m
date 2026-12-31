
clc;
clear;
close all;

projectPath = 'C:\Users\zahra\Documents\Persian_Speech_Recognition_GMM_HMM';

resultFile = fullfile(projectPath,'Results','GMM_HMM_Results.mat');

data = load(resultFile);

% Read confusion matrix
C = data.ConfusionMatrix;

disp('Confusion Matrix:');
disp(C);

% Calculate performance metrics
TP = C(1,1);
FN = C(1,2);
FP = C(2,1);
TN = C(2,2);

accuracy = (TP + TN) / sum(C(:)) * 100;

sensitivity = TP / (TP + FN) * 100;

specificity = TN / (TN + FP) * 100;

precision = TP / (TP + FP) * 100;

F1_score = 2 * precision * sensitivity / ...
    (precision + sensitivity);

% Display results
fprintf('\n===== GMM-HMM Performance =====\n');

fprintf('Accuracy: %.2f %%\n',accuracy);
fprintf('Sensitivity (Salam): %.2f %%\n',sensitivity);
fprintf('Specificity (Khodahafez): %.2f %%\n',specificity);
fprintf('Precision (Salam): %.2f %%\n',precision);
fprintf('F1-score: %.2f %%\n',F1_score);

% Save metrics
PerformanceMetrics.ConfusionMatrix = C;
PerformanceMetrics.Accuracy = accuracy;
PerformanceMetrics.Sensitivity = sensitivity;
PerformanceMetrics.Specificity = specificity;
PerformanceMetrics.Precision = precision;
PerformanceMetrics.F1Score = F1_score;

save(fullfile(projectPath,'Results', ...
    'Final_Performance_Metrics.mat'),'PerformanceMetrics');

disp('Performance metrics saved successfully.');
