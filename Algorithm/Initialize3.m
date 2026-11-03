function [H, B] = Initialize3(landmark, real2, KK)
% Initialize3: Pure MATLAB fallback for landmark initialization
% Input:
%   landmark: list of landmark indices
%   real2: ground truth labels or number of nodes
%   KK: number of dynamic nodes
% Output:
%   H: initial factor matrix (na x nb)
%   B: initial factor matrix (na x nb)

na = length(landmark);
nb = na + KK;

% Set non-negative initial values
H = abs(randn(na, nb)) * 0.1 + 0.05;
B = abs(randn(na, nb)) * 0.1 + 0.05;

% Set landmark identity structure
H(:, 1:na) = eye(na) * 0.5 + 0.05;
B(:, 1:na) = eye(na) * 0.5 + 0.05;

end
