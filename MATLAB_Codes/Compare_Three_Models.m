
clc;
clear;
close all;

fprintf('========================================\n');
fprintf('THREE MODEL COMPARISON\n');
fprintf('========================================\n');

projectPath = 'C:\Users\zahra\Documents\Persian_Speech_Recognition_GMM_HMM';
resultsPath = fullfile(projectPath, 'Results');

% Load confusion matrices
GMMData = load(fullfile(resultsPath, 'GMM_HMM_Results.mat'));
MLPData = load(fullfile(resultsPath, 'Neural_Network_Cross_Validation_Results.mat'));
DeepData = load(fullfile(resultsPath, 'Deep_Neural_Network_CV_Results.mat'));

CGMM = GMMData.ConfusionMatrix;
CMLP = MLPData.C;
CDeep = DeepData.C;

% Calculate performance metrics
methods = {'GMM-HMM'; 'MLP Neural Network'; 'Deep Neural Network'};

allMatrices = {CGMM, CMLP, CDeep};

Accuracy = zeros(3,1);
Sensitivity = zeros(3,1);
Specificity = zeros(3,1);
Precision = zeros(3,1);
F1Score = zeros(3,1);

for i = 1:3

    C = allMatrices{i};

    TP = C(1,1);
    FN = C(1,2);
    FP = C(2,1);
    TN = C(2,2);

    Accuracy(i) = 100 * (TP + TN) / sum(C(:));

    Sensitivity(i) = 100 * TP / max(TP + FN, 1);

    Specificity(i) = 100 * TN / max(TN + FP, 1);

    Precision(i) = 100 * TP / max(TP + FP, 1);

    F1Score(i) = 2 * Precision(i) * Sensitivity(i) / ...
        max(Precision(i) + Sensitivity(i), eps);

end

ComparisonTable = table(methods, Accuracy, Sensitivity, ...
    Specificity, Precision, F1Score);

fprintf('\nThree Model Performance Comparison:\n');
disp(ComparisonTable);

% Save comparison table
writetable(ComparisonTable, ...
    fullfile(resultsPath, 'Three_Model_Comparison.xlsx'));

save(fullfile(resultsPath, 'Three_Model_Comparison.mat'), ...
    'ComparisonTable', 'CGMM', 'CMLP', 'CDeep');

% Plot comparison
figure('Name', 'Three Model Performance Comparison');

metrics = [Accuracy, Sensitivity, Specificity, Precision, F1Score];

bar(metrics);

set(gca, 'XTickLabel', methods);
xtickangle(15);

ylabel('Performance (%)');
ylim([0 105]);

title('Performance Comparison of Three Models');

legend({'Accuracy', 'Sensitivity', 'Specificity', ...
    'Precision', 'F1-Score'}, 'Location', 'southoutside');

grid on;

saveas(gcf, fullfile(resultsPath, ...
    'Three_Model_Comparison.png'));

savefig(gcf, fullfile(resultsPath, ...
    'Three_Model_Comparison.fig'));

fprintf('\nThree model comparison completed successfully.\n');
fprintf('Files saved in Results folder.\n');
