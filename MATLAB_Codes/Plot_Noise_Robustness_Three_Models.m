
clc;
clear;
close all;

projectPath = 'C:\Users\zahra\Documents\Persian_Speech_Recognition_GMM_HMM';
resultsPath = fullfile(projectPath,'Results');

load(fullfile(resultsPath, ...
    'Noise_Robustness_Three_Models_Results.mat'));

conditions = {'Clean','20 dB','10 dB','5 dB'};

accuracy = zeros(4,3);

for i = 1:4
    accuracy(i,1) = allResults(i).GMM_HMM.Metrics.Accuracy;
    accuracy(i,2) = allResults(i).MLP.Metrics.Accuracy;
    accuracy(i,3) = allResults(i).DeepNN.Metrics.Accuracy;
end

figure('Name','Three Model Noise Robustness');

bar(accuracy);

set(gca,'XTickLabel',conditions);

xlabel('Noise Condition');
ylabel('Accuracy (%)');

title('Noise Robustness Comparison of Three Models');

legend({'GMM-HMM','MLP Neural Network', ...
    'Deep Neural Network'},'Location','best');

ylim([0 110]);
grid on;

saveas(gcf,fullfile(resultsPath, ...
    'Noise_Robustness_Three_Models.png'));

savefig(gcf,fullfile(resultsPath, ...
    'Noise_Robustness_Three_Models.fig'));

fprintf('Three-model noise robustness plots saved successfully.\n');
