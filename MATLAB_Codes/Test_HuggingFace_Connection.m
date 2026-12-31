clc;
clear;

% Import Hugging Face datasets library
ds = py.importlib.import_module('datasets');

% Check dataset information
datasetInfo = ds.load_dataset_builder('MASaraji/PAZHVAK');

disp('Hugging Face dataset connection successful!');
disp(datasetInfo.info.description);