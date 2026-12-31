clc;
clear;
close all;

projectPath = pwd;

load(fullfile(projectPath,'Results', ...
    'Neural_Network_Cross_Validation_Results.mat'));

% Confusion Matrix Plot
figure;

confusionchart(C,{'Salam','Khodahafez'});

title('Neural Network Confusion Matrix');

saveas(gcf,fullfile(projectPath,'Results', ...
    'Neural_Network_Confusion_Matrix.png'));

% Accuracy Plot
figure;

bar(accuracy);

ylim([0 100]);

ylabel('Accuracy (%)');
title('Neural Network Classification Accuracy');

xticklabels({'MLP Neural Network'});

grid on;

saveas(gcf,fullfile(projectPath,'Results', ...
    'Neural_Network_Accuracy.png'));

disp('Neural network plots saved successfully.');