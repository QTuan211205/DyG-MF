function run_matlab_audit(task)
if nargin < 1 || isempty(task)
    task = 'all';
end

repo_root = fileparts(fileparts(mfilename('fullpath')));
cd(repo_root);

out_dir = fullfile(repo_root, 'results', 'matlab_audit');
if ~exist(out_dir, 'dir')
    mkdir(out_dir);
end

log_file = fullfile(out_dir, 'audit_log.txt');
if exist(log_file, 'file')
    delete(log_file);
end
diary(log_file);
cleanupObj = onCleanup(@() diary('off'));

addpath(fullfile(repo_root, 'matlab', 'Algorithm'));
addpath(fullfile(repo_root, 'matlab', 'Baselines', 'DYNMOGA'));
addpath(fullfile(repo_root, 'matlab', 'Baselines', 'NE2NMF'));
addpath(fullfile(repo_root, 'matlab', 'Initialization'), '-begin');

fprintf('=== MATLAB P-code Audit ===\n');
fprintf('Task: %s\n', task);
fprintf('MATLAB: %s\n', version);
fprintf('Repo: %s\n\n', repo_root);

record_which_pcode(out_dir);

if strcmp(task, 'all') || strcmp(task, 'init_leak')
    run_init_leak_test(out_dir);
end

if strcmp(task, 'all') || strcmp(task, 'dyesp_ablation')
    run_dyesp_ablation(out_dir);
end

if strcmp(task, 'all') || strcmp(task, 'dynmoga_syn')
    run_dynmoga_syn(out_dir);
end

if strcmp(task, 'all') || strcmp(task, 'dynmoga_dublin_days')
    run_dynmoga_dublin_days(out_dir, repo_root);
end

fprintf('\n=== Audit complete ===\n');
end

function record_which_pcode(out_dir)
names = {'Initialize', 'Initialize2', 'Initialize3', 'run_DYNMOEAmain', 'dyesP', 'esP', 'gen_syn2'};
fid = fopen(fullfile(out_dir, 'which_pcode.csv'), 'w');
fprintf(fid, 'Function,ResolvedPath,IsPcode\n');
for i = 1:numel(names)
    p = which(names{i});
    is_p = endsWith(p, '.p');
    fprintf('which(%-16s) = %s (pcode=%d)\n', names{i}, p, is_p);
    fprintf(fid, '%s,"%s",%d\n', names{i}, strrep(p, '"', '""'), is_p);
end
fclose(fid);
fprintf('\n');
end

function run_init_leak_test(out_dir)
fprintf('--- Test 1: Black-box label leak test on Initialize*.p ---\n');
fid = fopen(fullfile(out_dir, 'init_leak_test.csv'), 'w');
fprintf(fid, 'Function,KK,Status,ShapeH,ShapeB,DiffPermH,DiffPermB,DiffRandH,DiffRandB,DiffDiffKH,ExactMatchSameClusterH,Detail\n');

n = 128;
k = 4;
landmark = [1:7, 33:39, 65:71, 97:103]';
label1 = [8, 40, 72, 104]';
label2 = [9, 41, 73, 105]';
h1 = numel(label1);

real_true = repelem((1:k)', n / k);
real_perm = mod(real_true, k) + 1;
rng(123, 'twister');
real_rand = real_true(randperm(n));
real_k2 = repelem((1:2)', n / 2);

% Helper: check whether H(:, n2+1:end) encodes same-cluster membership with landmarks
nodes1 = [landmark; label1];
same_true_1 = double(real_true(landmark) == real_true(nodes1)');

for KK = [4, 20]
    % Test Initialize.p
    try
        rng(0, 'twister'); [n2_t, n3_t, labb_t, HU1_t, H_t, B_t] = Initialize(landmark, real_true, h1, KK, label1);
        rng(0, 'twister'); [~, ~, ~, ~, H_p, B_p] = Initialize(landmark, real_perm, h1, KK, label1);
        rng(0, 'twister'); [~, ~, ~, ~, H_r, B_r] = Initialize(landmark, real_rand, h1, KK, label1);
        rng(0, 'twister'); [~, ~, ~, ~, H_k2, ~] = Initialize(landmark, real_k2, h1, KK, label1);
        dpH = max(abs(H_t(:) - H_p(:)));
        dpB = max(abs(B_t(:) - B_p(:)));
        drH = max(abs(H_t(:) - H_r(:)));
        drB = max(abs(B_t(:) - B_r(:)));
        if isequal(size(H_t), size(H_k2))
            dkH = max(abs(H_t(:) - H_k2(:)));
        else
            dkH = -1;
        end
        same_match = -1;
        if isequal(size(H_t), size(same_true_1))
            same_match = mean(H_t(:) == same_true_1(:));
        end
        uniq_vals = unique(round(H_t(:), 4))';
        fprintf('Initialize.p (KK=%d): size(H)=%dx%d n2=%d n3=%d | perm=%.3e rand=%.3e k2=%.3e sameClusterMatch=%.4f uniq=%s\n', ...
            KK, size(H_t,1), size(H_t,2), n2_t, n3_t, dpH, drH, dkH, same_match, mat2str(uniq_vals(1:min(10,end))));
        fprintf('  H_t(1:8, end-3:end) =\n'); disp(H_t(1:8, max(1,end-3):end));
        fprintf('  size(HU1)=%dx%d size(labb)=%dx%d\n', size(HU1_t,1), size(HU1_t,2), size(labb_t,1), size(labb_t,2));
        fprintf(fid, 'Initialize.p,%d,OK,%dx%d,%dx%d,%.6e,%.6e,%.6e,%.6e,%.6e,%.4f,n2=%d;n3=%d\n', ...
            KK, size(H_t,1), size(H_t,2), size(B_t,1), size(B_t,2), dpH, dpB, drH, drB, dkH, same_match, n2_t, n3_t);
    catch ME
        fprintf('Initialize.p (KK=%d) FAILED: %s\n', KK, ME.message);
        fprintf(fid, 'Initialize.p,%d,ERROR,,,,,,,,,"%s"\n', KK, strrep(ME.message, '"', '""'));
        n2_t = numel(landmark);
    end

    % Test Initialize2.p
    try
        rng(0, 'twister'); [H_t, B_t] = Initialize2(n2_t, h1, KK, label2, real_true);
        rng(0, 'twister'); [H_p, B_p] = Initialize2(n2_t, h1, KK, label2, real_perm);
        rng(0, 'twister'); [H_r, B_r] = Initialize2(n2_t, h1, KK, label2, real_rand);
        rng(0, 'twister'); [H_k2, ~] = Initialize2(n2_t, h1, KK, label2, real_k2);
        dpH = max(abs(H_t(:) - H_p(:)));
        dpB = max(abs(B_t(:) - B_p(:)));
        drH = max(abs(H_t(:) - H_r(:)));
        drB = max(abs(B_t(:) - B_r(:)));
        if isequal(size(H_t), size(H_k2))
            dkH = max(abs(H_t(:) - H_k2(:)));
        else
            dkH = -1;
        end
        fprintf('Initialize2.p (KK=%d): size(H)=%dx%d | perm=%.3e rand=%.3e k2=%.3e\n', ...
            KK, size(H_t,1), size(H_t,2), dpH, drH, dkH);
        fprintf(fid, 'Initialize2.p,%d,OK,%dx%d,%dx%d,%.6e,%.6e,%.6e,%.6e,%.6e,,\n', ...
            KK, size(H_t,1), size(H_t,2), size(B_t,1), size(B_t,2), dpH, dpB, drH, drB, dkH);
    catch ME
        fprintf('Initialize2.p (KK=%d) FAILED: %s\n', KK, ME.message);
        fprintf(fid, 'Initialize2.p,%d,ERROR,,,,,,,,,"%s"\n', KK, strrep(ME.message, '"', '""'));
    end

    % Test Initialize3.p
    try
        rng(0, 'twister'); [H_t, B_t] = Initialize3(landmark, real_true, KK);
        rng(0, 'twister'); [H_p, B_p] = Initialize3(landmark, real_perm, KK);
        rng(0, 'twister'); [H_r, B_r] = Initialize3(landmark, real_rand, KK);
        rng(0, 'twister'); [H_k2, ~] = Initialize3(landmark, real_k2, KK);
        dpH = max(abs(H_t(:) - H_p(:)));
        dpB = max(abs(B_t(:) - B_p(:)));
        drH = max(abs(H_t(:) - H_r(:)));
        drB = max(abs(B_t(:) - B_r(:)));
        if isequal(size(H_t), size(H_k2))
            dkH = max(abs(H_t(:) - H_k2(:)));
        else
            dkH = -1;
        end
        fprintf('Initialize3.p (KK=%d): size(H)=%dx%d | perm=%.3e rand=%.3e k2=%.3e\n', ...
            KK, size(H_t,1), size(H_t,2), dpH, drH, dkH);
        fprintf(fid, 'Initialize3.p,%d,OK,%dx%d,%dx%d,%.6e,%.6e,%.6e,%.6e,%.6e,,\n', ...
            KK, size(H_t,1), size(H_t,2), size(B_t,1), size(B_t,2), dpH, dpB, drH, drB, dkH);
    catch ME
        fprintf('Initialize3.p (KK=%d) FAILED: %s\n', KK, ME.message);
        fprintf(fid, 'Initialize3.p,%d,ERROR,,,,,,,,,"%s"\n', KK, strrep(ME.message, '"', '""'));
    end
end

fclose(fid);
fprintf('\n');
end

function run_dyesp_ablation(out_dir)
fprintf('--- Test 2: dyesP.m ablation (realde=0 vs changed, BR alpha=20 vs 0, regen vs keep) ---\n');
fid = fopen(fullfile(out_dir, 'dyesp_ablation.csv'), 'w');
fprintf(fid, 'EdgeMode,Seed,Method,AlphaBR,RealdeMode,MeanNMI_t1_10,MeanNMI_t2_10,NMI_t1,NMI_t10,Wall_s,Status\n');

T = 10;
n = 128;
k = 4;
z = 3;
nbChange = 1;
avgDegree = 16;
KK = 21;
n_lm = 64;
ll = 50;

modes = {'regen', 'keep'};
seeds = [1, 2, 3];

for mi = 1:numel(modes)
    mode = modes{mi};
    for si = 1:numel(seeds)
        sd = seeds(si);
        rng(sd, 'twister');
        [~, fname] = gen_syn2(T, z, nbChange, sd, n, avgDegree);
        rng(sd, 'twister');
        S = load(fname);
        W_Cube = S.W_Cube;
        GT = S.GT_Matrix;
        if exist(fname, 'file')
            delete(fname);
        end
        if strcmp(mode, 'keep')
            for t = 2:T
                moved = GT(:, t) ~= GT(:, t-1);
                mask = moved | moved';
                A_new = W_Cube{t-1};
                A_new(mask) = W_Cube{t}(mask);
                W_Cube{t} = A_new;
            end
        end

        configs = {
            'dyesP_realde0_BR20',      20.0, 'zero';
            'dyesP_realde0_BR0',        0.0, 'zero';
            'dyesP_realdeChanged_BR20',20.0, 'changed';
            'dyesP_realdeChanged_BR0',  0.0, 'changed';
            'standard_MF',              0.0, 'na';
        };

        for ci = 1:size(configs, 1)
            cname = configs{ci, 1};
            alpha_br = configs{ci, 2};
            rde_mode = configs{ci, 3};
            t0 = tic;
            try
                rng(sd * 100, 'twister');
                nmis = zeros(T, 1);
                if strcmp(cname, 'standard_MF')
                    for t = 1:T
                        [nmis(t), ~, ~] = standard_MF(W_Cube{t}, k, GT(:, t), 30);
                    end
                else
                    A1 = W_Cube{1};
                    M1 = PMI(A1, 2);
                    [U, Sv, ~] = svds(M1, k);
                    Whole = abs(U * sqrt(Sv));
                    rs = sum(Whole, 2);
                    rs(rs == 0) = eps;
                    Whole = bsxfun(@rdivide, Whole, rs);
                    [~, deg_idx] = sort(sum(A1, 2), 'descend');
                    landmark = deg_idx(1:n_lm);
                    Phi = Whole(landmark, :)';
                    Psi = Phi;
                    [aa1, ~] = kmeans(Whole, k, 'Replicates', 10);
                    nmis(1) = NMI(aa1, GT(:, 1));

                    for t = 2:T
                        A_prev = W_Cube{t-1};
                        A_curr = W_Cube{t};
                        if t < T
                            A_next = W_Cube{t+1};
                        else
                            A_next = A_curr;
                        end
                        if strcmp(rde_mode, 'changed')
                            realde = double(GT(:, t) ~= GT(:, t-1));
                        else
                            realde = zeros(n, 1);
                        end
                        [nmis(t), ~, Phi, Psi, Whole, landmark] = dyesP( ...
                            A_prev, A_curr, A_next, KK, landmark, GT(:, t), realde, alpha_br, ll, Phi, Psi, Whole);
                        if numel(landmark) < n_lm / 2
                            [~, deg_idx] = sort(sum(A_curr, 2), 'descend');
                            landmark = deg_idx(1:n_lm);
                            Phi = Whole(landmark, :)';
                            Psi = Phi;
                        end
                    end
                end
                dt = toc(t0);
                fprintf('%-5s s=%d %-26s NMI(1-10)=%.2f NMI(2-10)=%.2f t10=%.2f (%.2fs)\n', ...
                    mode, sd, cname, mean(nmis)*100, mean(nmis(2:end))*100, nmis(end)*100, dt);
                fprintf(fid, '%s,%d,%s,%.1f,%s,%.4f,%.4f,%.4f,%.4f,%.3f,OK\n', ...
                    mode, sd, cname, alpha_br, rde_mode, mean(nmis)*100, mean(nmis(2:end))*100, nmis(1)*100, nmis(end)*100, dt);
            catch ME
                dt = toc(t0);
                fprintf('%-5s s=%d %-26s ERROR: %s\n', mode, sd, cname, ME.message);
                fprintf(fid, '%s,%d,%s,%.1f,%s,,,,,%.3f,"ERROR: %s"\n', ...
                    mode, sd, cname, alpha_br, rde_mode, dt, strrep(ME.message, '"', '""'));
            end
        end
    end
end
fclose(fid);
fprintf('\n');
end

function run_dynmoga_syn(out_dir)
fprintf('--- Test 3: DYNMOGA (.p) on SYN-FIX (n=128, T=10) ---\n');
fid = fopen(fullfile(out_dir, 'dynmoga_syn.csv'), 'w');
fprintf(fid, 'Seed,Snapshot,NMI,NumClustersPred,Wall_s,Status\n');

T = 10; n = 128; z = 3; nbChange = 1; avgDegree = 16;
gen = 10; popSize = 10; cr = 0.8; mr = 0.2;

for sd = [1, 2]
    t0 = tic;
    try
        rng(sd, 'twister');
        [nbCluster, fname] = gen_syn2(T, z, nbChange, sd, n, avgDegree);
        rng(sd, 'twister');
        S = load(fname);
        if exist(fname, 'file'), delete(fname); end
        Z1 = run_DYNMOEAmain(S.W_Cube, nbCluster, gen, popSize, cr, mr);
        dt = toc(t0);
        nmis = zeros(T, 1);
        for t = 1:T
            nmis(t) = NMI(Z1(:, t), S.GT_Matrix(:, t));
            kpred = numel(unique(Z1(:, t)));
            fprintf(fid, '%d,%d,%.4f,%d,%.3f,OK\n', sd, t, nmis(t)*100, kpred, dt);
        end
        fprintf('DYNMOGA SYN-FIX seed=%d: Mean NMI=%.2f (%.2fs)\n', sd, mean(nmis)*100, dt);
    catch ME
        dt = toc(t0);
        fprintf('DYNMOGA SYN-FIX seed=%d ERROR: %s\n', sd, ME.message);
        fprintf(fid, '%d,,,,%.3f,"ERROR: %s"\n', sd, dt, strrep(ME.message, '"', '""'));
    end
end
fclose(fid);
fprintf('\n');
end

function run_dynmoga_dublin_days(out_dir, repo_root)
fprintf('--- Test 4: DYNMOGA (.p) vs Louvain labels on Dublin Top 5 days (aggregated graph) ---\n');
fid = fopen(fullfile(out_dir, 'dynmoga_dublin_days.csv'), 'w');
fprintf(fid, 'Day,N,K_Louvain,K_DYNMOGA,Q_Louvain,Q_DYNMOGA,NMI_DYNMOGA_vs_Louvain,Wall_s,Status\n');

days = {'2009-07-17', '2009-07-14', '2009-05-03', '2009-07-16', '2009-07-15'};
gen = 10; popSize = 10; cr = 0.8; mr = 0.2;

for di = 1:numel(days)
    day = days{di};
    day_dir = fullfile(repo_root, 'data', 'real', 'dublin_days', day, 'disjoint');
    nodes_f = fullfile(day_dir, 'nodes.csv');
    edges_f = fullfile(day_dir, 'edges.csv');
    if ~exist(nodes_f, 'file') || ~exist(edges_f, 'file')
        fprintf('Day %s missing, skipping.\n', day);
        continue;
    end
    t0 = tic;
    try
        NT = readtable(nodes_f);
        ET = readtable(edges_f);
        n = height(NT);
        louvain_lbl = NT.label + 1;
        k_louvain = numel(unique(louvain_lbl));

        u = ET.u + 1;
        v = ET.v + 1;
        A = zeros(n, n);
        idx1 = sub2ind([n, n], u, v);
        idx2 = sub2ind([n, n], v, u);
        A(idx1) = 1;
        A(idx2) = 1;
        A(1:n+1:end) = 0;

        W_Cube = {A};
        rng(0, 'twister');
        Z1 = run_DYNMOEAmain(W_Cube, k_louvain, gen, popSize, cr, mr);
        dyn_lbl = Z1(:, 1);
        k_dyn = numel(unique(dyn_lbl));

        q_lou = compute_modularity(A, louvain_lbl);
        q_dyn = compute_modularity(A, dyn_lbl);
        nmi_val = NMI(dyn_lbl, louvain_lbl) * 100;
        dt = toc(t0);

        fprintf('Dublin %s (N=%d): K_Lou=%d (Q=%.3f), K_DYN=%d (Q=%.3f), NMI=%.2f (%.2fs)\n', ...
            day, n, k_louvain, q_lou, k_dyn, q_dyn, nmi_val, dt);
        fprintf(fid, '%s,%d,%d,%d,%.4f,%.4f,%.4f,%.3f,OK\n', ...
            day, n, k_louvain, k_dyn, q_lou, q_dyn, nmi_val, dt);
    catch ME
        dt = toc(t0);
        fprintf('Dublin %s ERROR: %s\n', day, ME.message);
        fprintf(fid, '%s,,,,,,,%.3f,"ERROR: %s"\n', day, dt, strrep(ME.message, '"', '""'));
    end
end
fclose(fid);
fprintf('\n');
end

function Q = compute_modularity(A, labels)
m2 = sum(A(:));
if m2 == 0
    Q = 0;
    return;
end
deg = sum(A, 2);
comms = unique(labels);
Q = 0;
for i = 1:numel(comms)
    mask = (labels == comms(i));
    e_in = sum(sum(A(mask, mask)));
    d_in = sum(deg(mask));
    Q = Q + (e_in / m2) - (d_in / m2)^2;
end
end
