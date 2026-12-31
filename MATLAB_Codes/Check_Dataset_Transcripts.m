clc;
clear;

T = readlines('Dataset/orthographic-transcript.txt');

idx = find(contains(T, 'سلام'));

disp('Lines containing Salam:');
disp(T(idx));