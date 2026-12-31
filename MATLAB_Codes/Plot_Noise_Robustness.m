
clc;
clear;
close all;

% Load noise robustness results
load(fullfile(pwd, 'Results', 'Noise_Robustness_Results.mat'));

% Extract accuracy values
conditions = {'Clean', 'SNR_20dB', 'SNR_10dB', 'SNR_5dB'};

GMM_Accuracy = zeros(1,4);
MLP_Accuracy = zeros(1,4);

for i = 1:4

    idx1 = strcmp(ComparisonTable.Method, 'GMM-HMM') & ...
           strcmp(ComparisonTable.Condition, conditions{i});

    idx2 = strcmp(ComparisonTable.Method, 'MLP Neural Network') & ...
           strcmp(ComparisonTable.Condition, conditions{i});

    GMM_Accuracy(i) = ComparisonTable.Accuracy(idx1);
    MLP_Accuracy(i) = ComparisonTable.Accuracy(idx2);

end

% Plot comparison
figure('Color','w');

plot(1:4, GMM_Accuracy, '-o', ...
    'LineWidth', 2, 'MarkerSize', 8);
hold on;

plot(1:4, MLP_Accuracy, '-s', ...
    'LineWidth', 2, 'MarkerSize', 8);

xticks(1:4);
xticklabels({'Clean','20 dB','10 dB','5 dB'});

xlabel('Noise Condition');
ylabel('Accuracy (%)');
title('Noise Robustness Comparison');

legend('GMM-HMM','MLP Neural Network', ...
    'Location','best');

ylim([0 110]);
grid on;

% Save figures
saveas(gcf, fullfile(pwd, 'Results', ...
    'Noise_Robustness_Comparison.png'));

savefig(gcf, fullfile(pwd, 'Results', ...
    'Noise_Robustness_Comparison.fig'));

disp('Noise robustness plots saved successfully.');
