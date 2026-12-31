
clc;
clear;

projectPath = 'C:\Users\zahra\Documents\Persian_Speech_Recognition_GMM_HMM';

outputFile = fullfile(projectPath,'Results', ...
    '12Class','Final_Project_File_List.txt');

allFiles = dir(fullfile(projectPath,'**','*'));

fid = fopen(outputFile,'w');

if fid == -1
    error('Could not create the file list.');
end

fprintf(fid,'FINAL PROJECT FILE INVENTORY\n');
fprintf(fid,'============================\n\n');

for i = 1:numel(allFiles)

    if ~allFiles(i).isdir

        filePath = fullfile(allFiles(i).folder,allFiles(i).name);

        fprintf(fid,'%s\n',filePath);

    end

end

fclose(fid);

fprintf('Project file inventory created successfully!\n');
fprintf('Saved at:\n%s\n',outputFile);
