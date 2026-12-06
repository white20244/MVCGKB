function [S_bar, G, Y_bar] = DM_BlockDiag(S)
% DM_BlockDiag: Block diagonalization and clustering using the DM decomposition
% (Section 4.3, Eqs. (4.35)-(4.37)).
%
% Input:
%   S     - n x n symmetric similarity matrix S*
%
% Outputs:
%   S_bar - Block diagonal matrix, S_bar = S(p,p)
%   G     - Permutation matrix, Y = G * Y_bar
%   Y_bar - Cluster labels in reordered node order

    [n, m] = size(S);
S=(S+S')/2;
    if n ~= m || ~issymmetric(S)
        error('S must be a square symmetric matrix.');
    end

    % Step 1: Construct symmetric sparsity pattern
    Adj = spones(sparse(S));
    Adj = spones(Adj + speye(n));

    % Step 2: Dulmage-Mendelsohn decomposition
    [p, ~, r, ~] = dmperm(Adj);

    % Step 3: Construct permutation matrix
    G = speye(n);
    G = G(:, p);

    % Step 4: Obtain block diagonal matrix, S_bar = G' * S * G
    S_bar = S(p, p);

    % Step 5: Obtain cluster labels in reordered order, Y_bar
    k = length(r) - 1;
    Y_bar = zeros(n, 1);

    for i = 1:k
        Y_bar(r(i):r(i+1)-1) = i;
    end
end
