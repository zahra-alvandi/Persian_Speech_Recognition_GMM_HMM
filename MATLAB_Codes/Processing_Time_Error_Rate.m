
clc;
clear;
close all;

%% Load Processing Results
load(fullfile(pwd, 'Results', ...
    'Processing_Time_Error_Rate.mat'));

%% Extract Data
methods = ProcessingResults.Method;
averageTimes = ProcessingResults.AverageTimePerSample_sec;
errorRates = ProcessingResults.ErrorRate;

%% Figure 1: Average Processing Time
figure('Color','w');

bar(averageTimes);

set(gca, 'XTick', 1:2, ...
    'XTickLabel', methods);

ylabel('Average Processing Time (seconds)');
title('Average Processing Time Comparison');

grid on;

for i = 1:length(averageTimes)
    text(i, averageTimes(i), ...
        sprintf('%.5f sec', averageTimes(i)), ...
        'HorizontalAlignment','center', ...
        'VerticalAlignment','bottom', ...
        'FontWeight','bold');
end

saveas(gcf, fullfile(pwd, 'Results', ...
    'Average_Processing_Time.png'));

savefig(gcf, fullfile(pwd, 'Results', ...
    'Average_Processing_Time.fig'));

%% Figure 2: Classification Error Rate
figure('Color','w');

bar(errorRates);

set(gca, 'XTick', 1:2, ...
    'XTickLabel', methods);

ylabel('Error Rate (%)');
title('Classification Error Rate Comparison');

ylim([0 10]);
yticks(0:2:10);

grid on;

% Display values even when error rate is zero
for i = 1:length(errorRates)

    text(i, 0.4, ...
        sprintf('%.1f%%', errorRates(i)), ...
        'HorizontalAlignment','center', ...
        'VerticalAlignment','bottom', ...
        'FontWeight','bold', ...
        'FontSize',12);

end

saveas(gcf, fullfile(pwd, 'Results', ...
    'Classification_Error_Rate.png'));

savefig(gcf, fullfile(pwd, 'Results', ...
    'Classification_Error_Rate.fig'));

%% Completion Message
disp(' ');
disp('==========================================');
disp('PROCESSING TIME AND ERROR RATE PLOTS');
disp('==========================================');

disp('Average processing time plot saved.');
disp('Classification error rate plot saved.');

disp('All plots saved successfully in Results folder.');
