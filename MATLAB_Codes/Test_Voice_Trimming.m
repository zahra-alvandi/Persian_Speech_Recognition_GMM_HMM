clc;
clear;

projectPath = pwd;

files = {
    fullfile(projectPath,'Raw_Audio','New_Test','New_Salam.wav')
    fullfile(projectPath,'Raw_Audio','New_Test','New_Khodahafez.wav')
};

for i = 1:numel(files)

    [x,fs] = audioread(files{i});

    if size(x,2) > 1
        x = mean(x,2);
    end

    % Remove very low-level background and silence
    threshold = 0.10 * max(abs(x));
    activeSamples = find(abs(x) > threshold);

    if isempty(activeSamples)
        fprintf('No active signal detected.\n');
        continue;
    end

    % Keep a small margin around speech
    margin = round(0.05 * fs);

    startSample = max(1,activeSamples(1)-margin);
    endSample = min(length(x),activeSamples(end)+margin);

    trimmedSignal = x(startSample:endSample);

    fprintf('\nFile: %s\n', files{i});
    fprintf('Original Duration: %.2f sec\n',length(x)/fs);
    fprintf('Trimmed Duration: %.2f sec\n',length(trimmedSignal)/fs);

    if i == 1
        outputName = 'New_Salam_Trimmed.wav';
    else
        outputName = 'New_Khodahafez_Trimmed.wav';
    end

    outputFolder = fullfile(projectPath,'Raw_Audio','New_Test');

    audiowrite(fullfile(outputFolder,outputName),trimmedSignal,fs);

end

disp('Voice trimming completed.');