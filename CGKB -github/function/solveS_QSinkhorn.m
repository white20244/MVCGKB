function S = solveS_QSinkhorn(A, F, eta, gamma, sk_max_iter, sk_tol, verbose)
% 二次 Sinkhorn: 对 Eq. (4.25) 的对偶做行/列交替精确最大化
%   S = (C + a*1' + 1*b')_+ ,  C = (2A + eta*FF') / (2(1+gamma))
n = size(A, 1);
C = (2*A + eta*(F*F')) / (2*(1+gamma));
a = zeros(n, 1);
b = zeros(1, n);
for t = 1:sk_max_iter
    a = row_shift(C + b);            % 行步: 使 S1 = 1
    b = row_shift((C + a)')';        % 列步: 使 S'1 = 1
    S = max(C + a + b, 0);
    err = max(abs(sum(S, 2) - 1));   % 列和在列步后已精确为 1
    if err < sk_tol
        break
    end
end
if verbose
    fprintf('  QSinkhorn: iter = %d, err = %.3e\n', t, err);
end
end

function a = row_shift(M)
% 对每一行求 a_i, 使 sum_j max(M(i,j) + a_i, 0) = 1
[m, n] = size(M);
Ms = sort(M, 2, 'descend');
th = (cumsum(Ms, 2) - 1) ./ (1:n);
r  = sum(Ms - th > 0, 2);
a  = -th(sub2ind([m, n], (1:m)', r));
end