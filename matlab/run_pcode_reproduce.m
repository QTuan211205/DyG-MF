function run_pcode_reproduce(task)
if nargin < 1 || isempty(task)
    task = 'all';
end

repo_root = fileparts(fileparts(mfilename('fullpath')));
cd(repo_root);

out_dir = fullfile(repo_root, 'results', 'pcode_reproduce_matlab');
if ~exist(out_dir, 'dir')
    mkdir(out_dir);
end

log_file = fullfile(out_dir, sprintf('log_%s.txt', task));
if exist(log_file, 'file')
    delete(log_file);
end
diary(log_file);
cleanup_diary = onCleanup(@() diary('off'));

addpath(fullfile(repo_root, 'matlab'));
addpath(fullfile(repo_root, 'matlab', 'Algorithm'));
addpath(fullfile(repo_root, 'matlab', 'Baselines', 'DYNMOGA'));
addpath(fullfile(repo_root, 'matlab', 'Baselines', 'NE2NMF'));
addpath(fullfile(repo_root, 'matlab', 'Initialization'), '-begin');

fprintf('=== MATLAB P-code Reproduce (%s) ===\n', task);
fprintf('MATLAB: %s\n', version);
record_which_pcode(out_dir);

if strcmp(task, 'all') || strcmp(task, 'esp_probe')
    probe_esp_leak(out_dir);
end

if strcmp(task, 'all') || strcmp(task, 'syn_dynmoga')
    run_syn_dynmoga(repo_root, out_dir);
end

if strcmp(task, 'dublin_labels_full')
    run_dublin_labels_full(repo_root, out_dir);
end

if strcmp(task, 'dublin_labels_cc')
    run_dublin_labels_cc(repo_root, out_dir);
end

if strcmp(task, 'dublin_labels_cc_if_missing')
    if ~exist(fullfile(out_dir, 'dublin_dynmoga_labels.csv'), 'file')
        run_dublin_labels_cc(repo_root, out_dir);
    else
        fprintf('Full Dublin labels already generated; skipping per-CC fallback.\n');
    end
end

if strcmp(task, 'dublin_dynmoga_full')
    run_dublin_dynmoga_full(repo_root, out_dir);
end

if strcmp(task, 'dublin_dynmoga_cc')
    run_dublin_dynmoga_cc(repo_root, out_dir);
end

if strcmp(task, 'dublin_dynmoga_cc_if_missing')
    if ~exist(fullfile(out_dir, 'dublin_dynmoga_pred.csv'), 'file')
        run_dublin_dynmoga_cc(repo_root, out_dir);
    else
        fprintf('Full Dublin 5-snapshot DYNMOGA predictions already generated; skipping per-CC fallback.\n');
    end
end

fprintf('=== Done (%s) ===\n', task);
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

function run_syn_dynmoga(repo_root, out_dir)
fprintf('--- DYNMOGA (.p, gen=10, popSize=10) on SYN-FIX & SYN-VAR (regen, seeds 0-4) ---\n');
syn_dir = fullfile(repo_root, 'data', 'pcode_reproduce', 'syn');
gen = 10; popSize = 10; cr = 0.8; mr = 0.2;

time_f = fullfile(out_dir, 'dynmoga_syn_times.csv');
fid = fopen(time_f, 'w');
fprintf(fid, 'Dataset,Seed,Wall_s,Step_s,Status\n');

specs = {
    'SYN-FIX', 'syn_fix', 128, 10, 4;
    'SYN-VAR', 'syn_var', 256, 10, 4;
};

for si = 1:size(specs, 1)
    dname = specs{si, 1};
    prefix = specs{si, 2};
    n = specs{si, 3};
    T = specs{si, 4};
    init_k = specs{si, 5};
    for sd = 0:4
        edge_f = fullfile(syn_dir, sprintf('%s_s%d_edges.csv', prefix, sd));
        pred_f = fullfile(out_dir, sprintf('pred_%s_s%d.csv', prefix, sd));
        t0 = tic;
        try
            ET = readtable(edge_f);
            W_Cube = cell(1, T);
            for t = 1:T
                mask = (ET.t == (t - 1));
                u = ET.u(mask) + 1;
                v = ET.v(mask) + 1;
                A = zeros(n, n);
                idx1 = sub2ind([n, n], u, v);
                idx2 = sub2ind([n, n], v, u);
                A(idx1) = 1;
                A(idx2) = 1;
                A(1:n+1:end) = 0;
                W_Cube{t} = A;
            end
            rng(sd, 'twister');
            Z1 = run_DYNMOEAmain(W_Cube, init_k, gen, popSize, cr, mr);
            rng(sd, 'twister');
            dt = toc(t0);
            step_s = dt / T;

            pf = fopen(pred_f, 'w');
            fprintf(pf, 'node');
            for t = 0:T-1
                fprintf(pf, ',t%d', t);
            end
            fprintf(pf, '\n');
            for node = 1:n
                fprintf(pf, '%d', node - 1);
                for t = 1:T
                    fprintf(pf, ',%d', round(Z1(node, t)) - 1);
                end
                fprintf(pf, '\n');
            end
            fclose(pf);

            fprintf('%s s%d: OK (wall=%.2fs, step=%.2fs)\n', dname, sd, dt, step_s);
            fprintf(fid, '%s,%d,%.4f,%.4f,OK\n', dname, sd, dt, step_s);
        catch ME
            dt = toc(t0);
            fprintf('%s s%d ERROR: %s\n', dname, sd, ME.message);
            fprintf(fid, '%s,%d,%.4f,,"ERROR: %s"\n', dname, sd, dt, strrep(ME.message, '"', '""'));
        end
    end
end
fclose(fid);
fprintf('\n');
end

function [A_sp, n] = load_dublin_agg_sparse(repo_root)
dub_dir = fullfile(repo_root, 'data', 'pcode_reproduce', 'dublin_11k_weighted');
NT = readtable(fullfile(dub_dir, 'nodes.csv'));
ET = readtable(fullfile(dub_dir, 'agg_edges.csv'));
n = height(NT);
u = ET.u + 1;
v = ET.v + 1;
w = double(ET.w);
A_sp = sparse([u; v], [v; u], [w; w], n, n);
end

function run_dublin_labels_full(repo_root, out_dir)
fprintf('--- Dublin 11K DYNMOGA labels (FULL 10,972 x 10,972 attempt) ---\n');
gen = 10; popSize = 10; cr = 0.8; mr = 0.2;
t0 = tic;
[A_sp, n] = load_dublin_agg_sparse(repo_root);
fprintf('Loaded A_agg sparse: N=%d, nnz=%d, weight_sum=%d\n', n, nnz(A_sp), round(sum(A_sp(:)) / 2));
A_full = full(A_sp);
rng(0, 'twister');
Z1 = run_DYNMOEAmain({A_full}, 304, gen, popSize, cr, mr);
rng(0, 'twister');
lbl = round(Z1(:, 1));
[~, ~, lbl0] = unique(lbl);
lbl0 = lbl0 - 1;
dt = toc(t0);
k_total = numel(unique(lbl0));

write_dublin_labels(out_dir, lbl0, 'full', k_total, dt, 'OK');
fprintf('Dublin full labels OK: K=%d, wall=%.2fs\n', k_total, dt);
end

function run_dublin_labels_cc(repo_root, out_dir)
fprintf('--- Dublin 11K DYNMOGA labels (PER-CC FALLBACK, 304 CCs) ---\n');
gen = 10; popSize = 10; cr = 0.8; mr = 0.2;
t0 = tic;
[A_sp, n] = load_dublin_agg_sparse(repo_root);
G = graph(A_sp);
[bins, bin_sizes] = conncomp(G);
n_cc = numel(bin_sizes);
fprintf('Found %d connected components (largest=%d)\n', n_cc, max(bin_sizes));

global_lbl = zeros(n, 1);
next_id = 0;
n_err = 0;
for cc = 1:n_cc
    nodes_cc = find(bins == cc);
    nodes_cc = nodes_cc(:);
    m = numel(nodes_cc);
    if m <= 2
        global_lbl(nodes_cc) = next_id;
        next_id = next_id + 1;
        continue;
    end
    A_cc = full(A_sp(nodes_cc, nodes_cc));
    k_init = max(2, min(10, floor(m / 5)));
    try
        rng(cc, 'twister');
        Z_cc = run_DYNMOEAmain({A_cc}, k_init, gen, popSize, cr, mr);
        rng(cc, 'twister');
        [~, ~, loc] = unique(round(Z_cc(:, 1)));
        loc = loc(:);
        global_lbl(nodes_cc) = next_id + (loc - 1);
        next_id = next_id + max(loc);
        if m >= 250
            fprintf('CC %d (m=%d): K=%d\n', cc, m, max(loc));
        end
    catch ME
        n_err = n_err + 1;
        fprintf('CC %d (size=%d) ERROR: %s -> assigning single cluster\n', cc, m, ME.message);
        global_lbl(nodes_cc) = next_id;
        next_id = next_id + 1;
    end
end
dt = toc(t0);
k_total = numel(unique(global_lbl));
status = sprintf('OK_cc_errors=%d', n_err);
write_dublin_labels(out_dir, global_lbl, 'per_cc_fallback', k_total, dt, status);
fprintf('Dublin per-CC labels OK: K=%d, wall=%.2fs, errors=%d\n', k_total, dt, n_err);
end

function write_dublin_labels(out_dir, lbl0, mode_str, k_total, wall_s, status)
final_lf = fullfile(out_dir, 'dublin_dynmoga_labels.csv');
tmp_lf = [final_lf, '.tmp'];
lf = fopen(tmp_lf, 'w');
fprintf(lf, 'node,label\n');
for i = 1:numel(lbl0)
    fprintf(lf, '%d,%d\n', i - 1, lbl0(i));
end
fclose(lf);
movefile(tmp_lf, final_lf, 'f');

final_mf = fullfile(out_dir, 'dublin_labels_meta.csv');
tmp_mf = [final_mf, '.tmp'];
mf = fopen(tmp_mf, 'w');
fprintf(mf, 'Mode,K,Wall_s,Status\n');
fprintf(mf, '%s,%d,%.4f,%s\n', mode_str, k_total, wall_s, status);
fclose(mf);
movefile(tmp_mf, final_mf, 'f');
end

function [snaps_sp, n, T] = load_dublin_snaps_sparse(repo_root)
dub_dir = fullfile(repo_root, 'data', 'pcode_reproduce', 'dublin_11k_weighted');
NT = readtable(fullfile(dub_dir, 'nodes.csv'));
ET = readtable(fullfile(dub_dir, 'snap_edges.csv'));
n = height(NT);
T = max(ET.t) + 1;
snaps_sp = cell(1, T);
for t = 1:T
    mask = (ET.t == (t - 1));
    u = ET.u(mask) + 1;
    v = ET.v(mask) + 1;
    w = double(ET.w(mask));
    snaps_sp{t} = sparse([u; v], [v; u], [w; w], n, n);
end
end

function run_dublin_dynmoga_full(repo_root, out_dir)
fprintf('--- Dublin 11K DYNMOGA 5-snapshot baseline (FULL attempt) ---\n');
meta_f = fullfile(out_dir, 'dublin_labels_meta.csv');
if exist(meta_f, 'file')
    meta_txt = fileread(meta_f);
    if contains(meta_txt, 'per_cc_fallback')
        fprintf('Skipping full 5-snapshot attempt because 1-snapshot labels fell back to per_cc_fallback.\n');
        return;
    end
end
gen = 10; popSize = 10; cr = 0.8; mr = 0.2;
t0 = tic;
[snaps_sp, n, T] = load_dublin_snaps_sparse(repo_root);
W_Cube = cell(1, T);
for t = 1:T
    W_Cube{t} = full(snaps_sp{t});
end
rng(0, 'twister');
Z1 = run_DYNMOEAmain(W_Cube, 200, gen, popSize, cr, mr);
rng(0, 'twister');
pred = -ones(n, T);
for t = 1:T
    active = sum(snaps_sp{t}, 2) > 0;
    [~, ~, loc] = unique(round(Z1(active, t)));
    pred(active, t) = loc - 1;
end
dt = toc(t0);
write_dublin_pred(out_dir, pred, 'full', dt, 'OK');
fprintf('Dublin full 5-snap DYNMOGA OK: wall=%.2fs\n', dt);
end

function run_dublin_dynmoga_cc(repo_root, out_dir)
fprintf('--- Dublin 11K DYNMOGA 5-snapshot baseline (PER-CC FALLBACK) ---\n');
gen = 10; popSize = 10; cr = 0.8; mr = 0.2;
t0 = tic;
[A_sp, n] = load_dublin_agg_sparse(repo_root);
[snaps_sp, ~, T] = load_dublin_snaps_sparse(repo_root);
G = graph(A_sp);
[bins, bin_sizes] = conncomp(G);
n_cc = numel(bin_sizes);

pred = -ones(n, T);
next_id = zeros(1, T);
n_err = 0;

for cc = 1:n_cc
    nodes_cc = find(bins == cc);
    nodes_cc = nodes_cc(:);
    for t = 1:T
        sub_A = snaps_sp{t}(nodes_cc, nodes_cc);
        act_loc = find(sum(sub_A, 2) > 0);
        m = numel(act_loc);
        if m == 0
            continue;
        end
        act_nodes = nodes_cc(act_loc);
        act_nodes = act_nodes(:);
        if m <= 2
            pred(act_nodes, t) = next_id(t);
            next_id(t) = next_id(t) + 1;
            continue;
        end
        A_sub = full(sub_A(act_loc, act_loc));
        k_init = max(2, min(10, floor(m / 5)));
        try
            rng(cc * 10 + t, 'twister');
            Z_sub = run_DYNMOEAmain({A_sub}, k_init, gen, popSize, cr, mr);
            rng(cc * 10 + t, 'twister');
            [~, ~, loc] = unique(round(Z_sub(:, 1)));
            loc = loc(:);
            pred(act_nodes, t) = next_id(t) + (loc - 1);
            next_id(t) = next_id(t) + max(loc);
        catch ME
            n_err = n_err + 1;
            fprintf('CC %d t=%d (m=%d) ERROR: %s\n', cc, t, m, ME.message);
            pred(act_nodes, t) = next_id(t);
            next_id(t) = next_id(t) + 1;
        end
    end
end
dt = toc(t0);
status = sprintf('OK_cc_errors=%d', n_err);
write_dublin_pred(out_dir, pred, 'per_cc_fallback', dt, status);
fprintf('Dublin per-CC 5-snap DYNMOGA OK: wall=%.2fs, errors=%d, K_t=%s\n', dt, n_err, mat2str(next_id));
end

function write_dublin_pred(out_dir, pred, mode_str, wall_s, status)
[n, T] = size(pred);
final_pf = fullfile(out_dir, 'dublin_dynmoga_pred.csv');
tmp_pf = [final_pf, '.tmp'];
pf = fopen(tmp_pf, 'w');
fprintf(pf, 'node');
for t = 0:T-1
    fprintf(pf, ',t%d', t);
end
fprintf(pf, '\n');
for i = 1:n
    fprintf(pf, '%d', i - 1);
    for t = 1:T
        fprintf(pf, ',%d', pred(i, t));
    end
    fprintf(pf, '\n');
end
fclose(pf);
movefile(tmp_pf, final_pf, 'f');

final_tf = fullfile(out_dir, 'dublin_dynmoga_times.csv');
tmp_tf = [final_tf, '.tmp'];
tf = fopen(tmp_tf, 'w');
fprintf(tf, 'Mode,Wall_s,Step_s,Status\n');
fprintf(tf, '%s,%.4f,%.4f,%s\n', mode_str, wall_s, wall_s / T, status);
fclose(tf);
movefile(tmp_tf, final_tf, 'f');
end
