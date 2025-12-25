clc; clear;
addpath('./funs');
addpath('./database/');

projev = 1.5;
rand('seed', 10);
tic;

dataset='3-sources.mat';
load(dataset);

gt=truth;
data={bbc, guardian, reuters};
numClust=length(unique(gt));

nOrder_range = 1:1:10;     
lambda_range = [0.01, 0.1];     

[best_result, best_record, best_time] = SRMVC_TFC(data, gt, numClust, nOrder_range, lambda_range, projev);

best_result = cell2mat(best_result);
fprintf('Best Parameters:  nOrder=%d, lambda=%.2f\n', best_record(1), best_record(2));
fprintf(['ACC = %.4f ,NMI = %.4f, F = %.4f, P = %.4f, R = %.4f, '...
             'AR = %.4f,  Entropy = %.4f\n'], ...
             best_result(1), best_result(2), best_result(3), best_result(4), best_result(5), best_result(6), best_result(7));
fprintf('Time: %.2f seconds\n', best_time);