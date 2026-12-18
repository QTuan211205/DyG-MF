% =========================================================================
% Master Experiment Script for DyG-MF in MATLAB
% LUU Y: ban MATLAB chi dung de tham khao (chua chay thu - may khong co MATLAB).
% Pipeline chinh, day du ablation va 5 seed: python reproduction/run_experiments.py
% Reproduce on dynamic graph datasets, compare TSMF vs Standard MF, and
% perform ablation study on Selective Embedding Updating.
% =========================================================================

clear; clc; close all;
rng(42);

% Add paths
addpath(genpath(pwd));

fprintf('=========================================================================\n');
fprintf('DyG-MF REPRODUCTION & EXPERIMENT SUITE (MATLAB)\n');
fprintf('Paper: Revisiting Dynamic Graph Clustering via Matrix Factorization\n');
fprintf('=========================================================================\n\n');

%% 1. Generate Synthetic Dynamic Graph (Newman benchmark)
T = 10;
n = 128;
n_clusters = 4;
z = 3;
nbChange = 1;
blogSize = n;
avgDegree = 16;

fprintf('1. Generating synthetic benchmark SYN-FIX (T=%d, n=%d, k=%d)...\n', T, n, n_clusters);
if exist('gen_syn2', 'file')
    [nbCluster, fname] = gen_syn2(T, z, nbChange, 42, blogSize, avgDegree);
    load(fname);
else
    error('gen_syn2.m not found. Ensure matlab/Baselines/DYNMOGA is in path.');
end

%% 2. Experiment 1: DyG-MF Reproduction
fprintf('\n--- 2. Running DyG-MF Across %d Snapshots ---\n', T);
KK = 32; % Dynamic nodes to select
n_landmarks = 16;
alpha = 0.01;
ll = 25; % Iterations

% Select initial landmarks (top degrees)
degrees = sum(W_Cube{1}, 2);
[~, deg_idx] = sort(degrees, 'descend');
landmark = deg_idx(1:n_landmarks);

% Step 1: Initialize at t = 1
A1 = W_Cube{1};
M1 = PMI(A1, 2);
[U, S, V] = svds(M1, n_clusters);
Whole = abs(U * sqrt(S));
row_s = sum(Whole, 2);
row_s(row_s == 0) = eps;
Whole = bsxfun(@rdivide, Whole, row_s);

Phi = Whole(landmark, :)';
Psi = Phi;
real1 = GT_Matrix(:, 1);
[aa1, ~] = kmeans(Whole, n_clusters, 'Replicates', 10);
nmi_history = zeros(T, 1);
nmi_history(1) = NMI(aa1, real1);
fprintf('Snapshot t = 1: NMI = %.4f\n', nmi_history(1));

% Step 2 to T: DyG-MF using dyesP
for t = 2:T
    A_curr = W_Cube{t};
    A_prev = W_Cube{t-1};
    if t < T
        A_next = W_Cube{t+1};
    else
        A_next = A_curr;
    end
    real_t = GT_Matrix(:, t);
    realde = zeros(n, 1); % Optional edge perturbation indicator
    
    [n2, aa1, Phi, Psi, Whole, landmark] = dyesP(A_prev, A_curr, A_next, KK, landmark, real_t, realde, alpha, ll, Phi, Psi, Whole);
    nmi_history(t) = n2;
    % dyesP loai cac landmark trung voi nut dong -> bo sung lai khi con qua it
    if numel(landmark) < n_landmarks / 2
        degrees = sum(A_curr, 2);
        [~, deg_idx] = sort(degrees, 'descend');
        landmark = deg_idx(1:n_landmarks);
        Phi = Whole(landmark, :)';
        Psi = Phi;
    end
    fprintf('Snapshot t = %d: NMI = %.4f\n', t, n2);
end
fprintf('Mean DyG-MF NMI: %.4f\n\n', mean(nmi_history));

%% 3. Experiment 2: Standard MF Comparison
fprintf('--- 3. Running Standard MF (Vanilla Baseline) Across %d Snapshots ---\n', T);
smf_history = zeros(T, 1);
for t = 1:T
    [smf_history(t), ~, ~] = standard_MF(W_Cube{t}, n_clusters, GT_Matrix(:, t), 30);
    fprintf('Snapshot t = %d: Standard MF NMI = %.4f\n', t, smf_history(t));
end
fprintf('Mean Standard MF NMI: %.4f\n\n', mean(smf_history));

%% 4. Summary Table
fprintf('=========================================================================\n');
fprintf('SUMMARY COMPARISON:\n');
fprintf('%-15s %-15s %-15s\n', 'Snapshot', 'DyG-MF NMI', 'Standard MF NMI');
fprintf('-------------------------------------------------------------------------\n');
for t = 1:T
    fprintf('t = %-11d %-15.4f %-15.4f\n', t, nmi_history(t), smf_history(t));
end
fprintf('-------------------------------------------------------------------------\n');
fprintf('%-15s %-15.4f %-15.4f\n', 'Mean', mean(nmi_history), mean(smf_history));
fprintf('=========================================================================\n');
