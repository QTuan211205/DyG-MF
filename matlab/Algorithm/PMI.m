function M = PMI(A, window_size)
% PMI computes the Positive Pointwise Mutual Information (PPMI) matrix
% based on the random walk transition probability (NetMF formulation).
% Input:
%   A: adjacency matrix (n x n)
%   window_size: random walk window size (default: 2)
% Output:
%   M: PPMI matrix (n x n)

if nargin < 2
    window_size = 2;
end

n = size(A, 1);
deg = sum(A, 2);
deg(deg == 0) = eps;
vol = sum(deg);

% Transition probability matrix P = D^-1 * A
inv_D = 1 ./ deg;
P = bsxfun(@times, A, inv_D);

% Accumulate sum_{r=1}^T P^r * D^-1
accum = zeros(n, n);
P_power = P;
for r = 1:window_size
    term = bsxfun(@times, P_power, inv_D');
    accum = accum + term;
    if r < window_size
        P_power = P_power * P;
    end
end
accum = accum / window_size;

b = 1.0;
val = (vol / b) * accum;
val(val <= eps) = eps;
M = log(val) - log(b);
M = max(M, 0);

% Symmetrize
M = (M + M') / 2.0;

end
