function probe_esp_leak(out_dir)
if nargin < 1 || isempty(out_dir)
    out_dir = fullfile(pwd, 'results', 'pcode_reproduce_matlab');
end
if ~exist(out_dir, 'dir')
    mkdir(out_dir);
end

fprintf('--- Probe: esP.m / Initialize*.p label leak on SYN-FIX gen_syn2 (n=128, t=1) ---\n');

sum_f = fullfile(out_dir, 'esp_probe_summary.csv');
lbl_f = fullfile(out_dir, 'esp_probe_labels.csv');
i23_f = fullfile(out_dir, 'init23_probe.csv');

fid_s = fopen(sum_f, 'w');
fprintf(fid_s, 'Seed,Mode,NMI_matlab,Wall_s,Status\n');
fid_l = fopen(lbl_f, 'w');
fprintf(fid_l, 'Seed,Mode,Node,Truth,Pred\n');

n = 128;
k = 4;
z = 3;
nbChange = 1;
avgDegree = 16;
T = 10;
S_sub = 50;
h1 = 2;
KK = k;
alpha = 20.0;
ll = 50;
modes = {'init_p_true', 'init_p_rand', 'random_init'};

for sd = [1, 2, 3]
    rng(sd, 'twister');
    [~, fname] = gen_syn2(T, z, nbChange, sd, n, avgDegree);
    rng(sd, 'twister');
    D = load(fname);
    if exist(fname, 'file')
        delete(fname);
    end
    A1 = double(D.W_Cube{1});
    real1 = D.GT_Matrix(:, 1);
    M1 = PMI(A1, 2);

    landmark = zeros(28, 1);
    ptr = 1;
    for c = 1:k
        idx_c = find(real1 == c);
        landmark(ptr:ptr+6) = idx_c(1:7);
        ptr = ptr + 7;
    end
    rest = (1:n)';
    rest(landmark) = [];
    labels_cell = cell(S_sub, 1);
    for c = 1:S_sub
        labels_cell{c} = rest((c-1)*h1+1:c*h1);
    end

    M00 = M1(landmark, landmark);
    [U, Sv, ~] = svds(M00, k);
    Phi_base = abs(U * sqrt(Sv));
    rs = sum(Phi_base, 2);
    rs(rs == 0) = eps;
    Phi_base = bsxfun(@rdivide, Phi_base, rs)';
    Psi_base = Phi_base;

    rng(sd * 1000 + 7, 'twister');
    real_rand = real1(randperm(n));

    for mi = 1:numel(modes)
        mode = modes{mi};
        t0 = tic;
        try
            rng(sd * 100 + mi, 'twister');
            Whole = run_esp_first_snap(M1, M00, Phi_base, Psi_base, landmark, labels_cell, h1, KK, alpha, ll, real1, real_rand, mode);
            [pred, ~] = kmeans(Whole, k, 'Replicates', 10);
            nmi_m = NMI(pred, real1) * 100;
            dt = toc(t0);
            fprintf('esP probe s=%d %-12s NMI_matlab=%.2f (%.2fs)\n', sd, mode, nmi_m, dt);
            fprintf(fid_s, '%d,%s,%.4f,%.3f,OK\n', sd, mode, nmi_m, dt);
            for node = 1:n
                fprintf(fid_l, '%d,%s,%d,%d,%d\n', sd, mode, node - 1, real1(node) - 1, pred(node) - 1);
            end
        catch ME
            dt = toc(t0);
            fprintf('esP probe s=%d %-12s ERROR: %s\n', sd, mode, ME.message);
            fprintf(fid_s, '%d,%s,,%.3f,"ERROR: %s"\n', sd, mode, dt, strrep(ME.message, '"', '""'));
        end
    end
end

fclose(fid_s);
fclose(fid_l);

probe_init23(i23_f);
fprintf('\n');
end

function Whole = run_esp_first_snap(M1, M00, Phi, Psi, landmark, labels_cell, h1, KK, alpha, ll, real_true, real_rand, mode)
n = size(M1, 1);
na = numel(landmark);
S_sub = numel(labels_cell);
nb = na + h1;
r = size(Phi, 1);
Whole = zeros(n, r);

M0_c = cell(S_sub, 1);
MB_c = cell(S_sub, 1);
for c = 1:S_sub
    lc = labels_cell{c};
    M0_c{c} = M1(landmark, lc);
    MB_c{c} = M1(lc, landmark);
end

hatM = cell(S_sub, S_sub);
for c = 1:S_sub
    lc = labels_cell{c};
    for o = 1:S_sub
        lo = labels_cell{o};
        hatM{c, o} = [M00, M0_c{o}; MB_c{c}, M1(lc, lo)];
    end
end

zero1 = zeros(na, na);
zero2 = zeros(nb, nb);
Pphi = Psi' * Phi;
Pphi_t = Phi' * Psi;

for c = 1:S_sub
    lc = labels_cell{c};
    if strcmp(mode, 'init_p_true')
        [~, ~, ~, ~, Hc, Bc] = Initialize(landmark, real_true, h1, KK, lc);
    elseif strcmp(mode, 'init_p_rand')
        [~, ~, ~, ~, Hc, Bc] = Initialize(landmark, real_rand, h1, KK, lc);
    else
        Hc = [eye(na), abs(randn(na, h1)) * 0.1 + 0.05];
        Bc = [eye(na), abs(randn(na, h1)) * 0.1 + 0.05];
    end

    a_mat = zeros(na, nb);
    b_mat = zeros(na, na);
    aa_mat = zeros(nb, na);
    bb_mat = zeros(na, na);
    for ok = 1:S_sub
        if ok == c
            continue;
        end
        L_ok = [M00; MB_c{ok}];
        R_ok = [M00, M0_c{ok}];
        a_mat = a_mat + L_ok' * hatM{ok, c};
        b_mat = b_mat + L_ok' * L_ok;
        aa_mat = aa_mat + hatM{c, ok}' * R_ok';
        bb_mat = bb_mat + R_ok * R_ok';
    end

    X = zeros(na, nb);
    for it = 1:ll
        S = [zero1, Hc; Hc', zero2];
        D = diag(sum(S, 2));
        LS = full(D - S);
        [evecs, ~] = eig(LS);
        F = evecs(:, 1:KK);
        for ii = 1:na
            for jj = 1:nb
                X(ii, jj) = norm(F(ii, :) - F(na + jj, :), 2);
            end
        end
        for oo = na+1:nb
            num_b = Pphi * Hc * hatM{c, c}(:, oo) + a_mat(:, oo);
            den_b = Pphi * (Hc * Hc') * Pphi_t * Bc(:, oo) + b_mat * Bc(:, oo) + eps;
            Bc(:, oo) = Bc(:, oo) .* (num_b ./ den_b);
        end
        for j = na+1:nb
            num_h = Pphi_t * Bc * hatM{c, c}(j, :)' + aa_mat(j, :)';
            den_h = Pphi_t * (Bc * Bc') * Pphi * Hc(:, j) + alpha * X(:, j) + bb_mat * Hc(:, j) + eps;
            Hc(:, j) = Hc(:, j) .* (num_h ./ den_h);
        end
    end

    WW = (Phi * Hc)';
    if c == 1
        Whole(landmark, :) = WW(1:na, :);
    end
    Whole(lc, :) = WW(na+1:nb, :);
end

AA = sum(Whole, 2);
AA(AA == 0) = eps;
Whole = bsxfun(@rdivide, Whole, AA);
end

function probe_init23(out_file)
fid = fopen(out_file, 'w');
fprintf(fid, 'Function,CallDesc,Status,Detail\n');

n = 128;
k = 4;
landmark = [1:7, 33:39, 65:71, 97:103]';
label2 = [9, 41]';
n2 = numel(landmark);
h1 = numel(label2);
KK = k;
real1 = repelem((1:k)', n / k);

calls = {
    'Initialize2.p', 'Initialize2(n2,h1,KK,label2,real1)', @() Initialize2(n2, h1, KK, label2, real1);
    'Initialize2.p', 'Initialize2(landmark,h1,KK,label2,real1)', @() Initialize2(landmark, h1, KK, label2, real1);
    'Initialize2.p', 'Initialize2(n2,h1,KK,label2,real1,landmark)', @() Initialize2(n2, h1, KK, label2, real1, landmark);
    'Initialize3.p', 'Initialize3(landmark,real1,KK)', @() Initialize3(landmark, real1, KK);
    'Initialize3.p', 'Initialize3(landmark,real1,h1,KK,label2)', @() Initialize3(landmark, real1, h1, KK, label2);
    'Initialize3.p', 'Initialize3(landmark,real1,label2)', @() Initialize3(landmark, real1, label2);
};

for i = 1:size(calls, 1)
    fn_name = calls{i, 1};
    desc = calls{i, 2};
    fn = calls{i, 3};
    try
        [H, B] = fn();
        detail = sprintf('size(H)=%dx%d;size(B)=%dx%d', size(H,1), size(H,2), size(B,1), size(B,2));
        fprintf('%s [%s] OK: %s\n', fn_name, desc, detail);
        fprintf(fid, '%s,"%s",OK,"%s"\n', fn_name, desc, detail);
    catch ME
        msg = strrep(ME.message, '"', '""');
        fprintf('%s [%s] ERROR: %s\n', fn_name, desc, ME.message);
        fprintf(fid, '%s,"%s",ERROR,"%s"\n', fn_name, desc, msg);
    end
end
fclose(fid);
end
