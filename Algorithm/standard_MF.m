function [nmi_val, labels, H] = standard_MF(A, c, ground_truth, max_iter)
% standard_MF: Vanilla Non-negative Matrix Factorization on the full PPMI matrix
% without temporal separation and without landmark/selective updating.
%
% Input:
%   A: Adjacency matrix (n x n)
%   c: Number of clusters (latent dimensions)
%   ground_truth: True cluster labels (n x 1) [optional]
%   max_iter: Number of NMF iterations (default: 30)
%
% Output:
%   nmi_val: NMI score against ground_truth
%   labels: Predicted cluster labels
%   H: Row-normalized node embedding matrix (n x c)

if nargin < 4
    max_iter = 30;
end

n = size(A, 1);
M = PMI(A, 2);

% Initialize full representation matrix H (n x c)
H = abs(randn(n, c)) * 0.1 + 0.05;

% Symmetric NMF multiplicative updates: H <- H .* (M*H) ./ (H*H'*H + eps)
for it = 1:max_iter
    MH = M * H;
    HHH = H * (H' * H);
    H = H .* (MH ./ (HHH + eps));
end

% Row-normalize representations
row_sum = sum(H, 2);
row_sum(row_sum == 0) = eps;
H = bsxfun(@rdivide, H, row_sum);

% K-means clustering
[labels, ~] = kmeans(H, c, 'Replicates', 10);

if nargin >= 3 && ~isempty(ground_truth)
    nmi_val = NMI(labels, ground_truth);
else
    nmi_val = 0;
end

end
