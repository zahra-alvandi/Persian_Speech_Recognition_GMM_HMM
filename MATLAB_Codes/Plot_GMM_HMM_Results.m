
clc;
clear;
close all;

projectPath = 'C:\Users\zahra\Documents\Persian_Speech_Recognition_GMM_HMM';

resultPath = fullfile(projectPath,'Results');

load(fullfile(resultPath,'Final_Performance_Metrics.mat'));

C = PerformanceMetrics.ConfusionMatrix;

%% 1. Confusion Matrix Plot

figure('Name','Confusion Matrix','Color','w');

confusionchart(C,{'Salam','Khodahafez'});

title('GMM-HMM Confusion Matrix');

saveas(gcf,fullfile(resultPath,'Confusion_Matrix.png'));

%% 2. Performance Metrics Bar Chart

metricNames = {'Accuracy','Sensitivity','Specificity','Precision','F1-score'};

metricValues = [ ...
    PerformanceMetrics.Accuracy, ...
    PerformanceMetrics.Sensitivity, ...
    PerformanceMetrics.Specificity, ...
    PerformanceMetrics.Precision, ...
    PerformanceMetrics.F1Score];

figure('Name','Performance Metrics','Color','w');

bar(metricValues);

ylim([0 110]);

ylabel('Percentage (%)');

title('GMM-HMM Performance Metrics');

set(gca,'XTick',1:5,'XTickLabel',metricNames);

xtickangle(25);

grid on;

for i = 1:length(metricValues)
    text(i,metricValues(i)+2, ...
        sprintf('%.1f%%',metricValues(i)), ...
        'HorizontalAlignment','center');
end

saveas(gcf,fullfile(resultPath,'Performance_Metrics.png'));

%% 3. Save Numerical Results

ResultsTable = table(metricNames',metricValues', ...
    'VariableNames',{'Metric','Value_Percent'});

writetable(ResultsTable, ...
    fullfile(resultPath,'Performance_Metrics.xlsx'));

disp('All plots and numerical results saved successfully.');

